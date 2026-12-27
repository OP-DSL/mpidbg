# mpidbg User Guide

How to build and use `mpidbg` for the features that are finished and verified on HPC clusters.
Design detail is in [ARCHITECTURE.md](ARCHITECTURE.md);
AI coding agent workflows and playbooks are in [AGENT_GUIDE.md](AGENT_GUIDE.md).

## 1. Build and install

Every way to install it (release tarball, Python wheel, Spack, environment module, source) is in
[INSTALL.md](INSTALL.md). `mpidbg` is a single Rust workspace. Build where your MPI and GDB live (a login node), not on a laptop:

```bash
curl https://sh.rustup.rs -sSf | sh          # once, user-space, no root
cargo build --release --locked --bins        # -> target/release/{mpidbg,mpidbg-daemon}
./scripts/install.sh ~/.local release        # optional: install into <prefix>/bin + <prefix>/lib/mpidbg
```

Keep `mpidbg` and `mpidbg-daemon` next to each other; the front end finds the daemon beside itself.
Preload shims (`libmpidbg_crash_guard.so`, `libmpidbg_heap_tracker.so`) are discovered in order from
`$MPIDBG_LIBEXEC_DIR`, `<prefix>/lib/mpidbg/`, `<prefix>/libexec/mpidbg/`, or next to `mpidbg-daemon`
(the Cargo `target/<profile>/` dev layout). On shared filesystems the installed prefix can be mounted
read-only (`0555`, e.g., an HPC module directory): compiled per-toolchain `PMPI` message-queue trackers
(`run --msgq`) are cached in `$MPIDBG_CACHE_DIR/msgq` (default `$XDG_CACHE_HOME/mpidbg/msgq` or
`~/.cache/mpidbg/msgq`), never inside the installation prefix.

Runtime needs on the cluster: `gdb` (any version that speaks `--interpreter=mi2`), plus `cuda-gdb` or
`rocgdb` for GPU codes. For `run --msgq` an `mpicc` for the job's own MPI must be on `PATH`
(or set `MPIDBG_MPICC`). Nothing else is linked (no ncurses, zmq, libdw, ssl).

## 2. Start a session

Compile the application with `-g` (and `-O0`/`-O1` if you want reliable locals). Then wrap your
normal launch line:

```bash
mpidbg run -- mpirun -np 8 ./app args...        # interactive TUI
mpidbg run -- srun -N 2 -n 16 ./app             # inside a Slurm allocation
mpidbg attach --job 123456                      # attach to a Slurm job that is already running
mpidbg attach --pbs-job 1234.server             # ... or a PBS job (experimental, see docs/PBS.md)
mpidbg --cli run -- srun -n 8 ./app             # line-mode REPL instead of the TUI
```

Ranks are held before `main`; set breakpoints, then `continue`.

Launch options (before `--`): `--heap` (heap tracking), `--sanitizers` (collect ASan/UBSan reports),
`--msgq` (MPI message-queue tracker; needed for `mqs`, `deadlock`, `comms`), `--start-at <mpi-init|main|hold>`
(where `run` leaves the ranks; default `mpi-init`, overrideable via `MPIDBG_START_AT` or `set start-at`).
Global CLI options include `--command-file` (`-x`, repeatable) and `--output` (`-o`, report base path).
Run `mpidbg --help` or `mpidbg <subcommand> --help` for the complete flag list.

Non-interactive and AI-agent use (see [AGENT_GUIDE.md](AGENT_GUIDE.md)):

```bash
mpidbg --batch -x script.dbg run -- srun -n 4 ./app      # run a command file and exit
mpidbg --offline -o report --hang-timeout 30 --max-time 600 run -- srun -n 64 ./app   # inside sbatch
mpidbg --agent --hang-timeout 15 -o triage run --msgq -- mpirun -np 4 ./app           # <1500-token Markdown digest
mpidbg --agent --raise-break my_fatal_error -o triage run --msgq -- mpirun -np 4 ./app  # also keep the frame that calls my_fatal_error
mpidbg session start --id s1 --msgq -- mpirun -np 4 ./app # persistent background session server
mpidbg session exec --id s1 "break main; continue; why-diverged"
mpidbg session stop --id s1
mpidbg --cli --logbook session run -- ...                # record an HTML+JSON logbook
```

`--offline` needs no terminal: it runs your `-x` commands, continues the job, triages crashes and
hangs (naming a deadlock cycle, incomplete collective, or collective parameter mismatch when `--msgq` is on),
and writes `report.html` + `report.json`. Adding `--agent` also prints a compact (`<= 1,500` token) Markdown
triage digest to stdout and writes `report.md`.
`--sample-interval N` adds a stack-tree snapshot every N seconds while the job runs.

## 3. Process sets: choosing which ranks a command applies to

Everything acts on the *focused* set (initially all ranks). A set expression is:

| Syntax | Meaning |
|---|---|
| `[0-3, 7]`, `0..7:2`, `{7, 12}` | explicit ranks, ranges, strides |
| `all`, `$all`, `$stopped`, `$running`, `$faulting` | built-in dynamic sets |
| `$name` | user set from `defset $name <expr>` |
| `a + b`, `a - b`, `a & b`, `~a` | union, difference, intersection, complement |

```
defset $workers $all - [0]
focus $workers            # focus a set (also: focus node 12 = ranks of stack-tree node #12)
viewset                   # list sets, '*' marks the focus
@[0-3] print x            # one-off scope for a single command  (also  [0-3] print x)
@$workers.omp print x     # thread qualifier, see section 7
```

## 4. Running and stopping

```
break solver.f90:42 if rank == 7     # per-rank conditional breakpoint
barrier file.c:100                   # hold arriving ranks until the whole scope has arrived
trace halo.f90:42 u(2,1), norm       # non-stopping tracepoint, ranks keep running
tracelog 20                          # last 20 aggregated tracepoint snapshots
watch counter                       # data watchpoint on every focused rank; stops when it changes
@[2] watch -l buf[10] if buf[10] > 5 # one rank, watch the address, conditional
rwatch x | awatch x                  # read / read-or-write watchpoints
info break | breaks | delete 3         # `breaks` is an alias of `info break`
continue | interrupt | next | step | finish
detach | kill | help                   # detach leaves ranks running; kill terminates the job
ranks                                # per-rank state and stop location, grouped
```

A watchpoint hit is reported like a breakpoint stop, with the value change, e.g.
`[2]: stopped in work (watch_demo.c:16) — watchpoint #3 \`guard\`: 0 -> 99`. Watchpoints use hardware debug
registers (a few per rank); set them once the variable is in scope (a global any time, a local after you
have stopped in its function). A watched local ends with `watchpoint #N went out of scope` when its frame returns.

Crashes (SIGSEGV, SIGABRT, ...) are triaged automatically: the faulting ranks go into `$faulting`
and are focused, with core-dump storms suppressed.

### Reverse debugging with rr (record once, replay anywhere)

Needs [`rr`](https://rr-project.org) on the node, `perf_event_paranoid <= 1`, and GDB >= 12 (set `MPIDBG_RR_GDB`).
```bash
mpidbg record --out /scratch/trace -- mpirun -np 4 ./app     # each rank -> /scratch/trace/rank-<R>
mpidbg replay /scratch/trace [./app]                          # all ranks start at the beginning of their trace
```
In the replay session everything works as live (breakpoints, `print`, `bt`, `watch`), plus
`reverse-continue (rc)`, `reverse-next (rn)`, `reverse-step (rs)`, `reverse-finish`. Typical use: `continue` to the
crash, `focus [2]`, `watch -l table[3]`, `reverse-continue` to land on the write that corrupted it.
Recording forces TCP for Open MPI (no shared-memory transport) and PMIx's message-based data store, runs ranks about
2-5x slower, and needs all ranks to finish before an abnormal exit if you want complete traces. A modern GDB (>= 11) is needed for `rr` replay target descriptions; set `MPIDBG_RR_GDB` if the system `gdb` is older.

### Post-mortem core-file triage (`mpidbg core`)

Load a set of ELF core dumps from a crashed MPI job directly into the parallel stack tree and
cross-rank inspection commands without re-running the job:
```bash
mpidbg core ./app core.0 core.1 core.2 core.3                 # explicit core files
mpidbg core ./app ./cores/                                    # directory (non-ET_CORE files ignored)
mpidbg --offline --agent -o postmortem core ./app ./cores/    # HTML/JSON/Markdown triage digest
mpidbg session start --core --id c1 -- ./app ./cores/         # persistent core session for follow-up exec
```
Rank IDs are inferred from `rank-<R>` / `rank_<R>` filenames when unique, or from contiguous
`core[._-]<R>` (`0..N`) names; otherwise cores are numbered `0..N` in sorted order. Core sessions
are read-only (`stree`, `ranks`, `why-diverged`, `diff-ranks`, `locals`, `print`, `stats`,
`outliers`, `x`/`examine`, `disas`, `regs`, `array`, and the TUI work; `continue`/`next`/`step`/`break`/`assign`
return a read-only error). Terminating signals reported by GDB (`SIGSEGV`, `SIGABRT`, `SIGBUS`,
`SIGFPE`, `SIGILL`) automatically populate `$faulting`.

## 5. Inspecting state across ranks

Output is de-duplicated: identical results collapse to one line with a rank list.

```
stree                     # merged Parallel Stack Tree (STAT-style): where every rank is, grouped by call path
bt                        # same, for the focus   (alias of stree)
why-diverged              # locate LCA user frame where ranks split, diff locals, and show branching source lines
diff-ranks [0-2] [3]      # side-by-side comparison of frames and differing vs identical locals between two rank sets
provenance                # the program's own calls whose results feed the stopped statement, with per-rank values (alias: prov)
raise [off | <func> [if <cond>]]  # stop at the first raise of an error handler (PetscError, LAMMPS Error::one/all, or <func>): the failing frame stays on the stack
frame [N|user|<func>]     # show or select stack frame (#N, innermost user frame, or function name)
up [N] | down [N]         # move N frames toward main (up) or toward leaf frame #0 (down)
print [/<x|X|d|u|o|t|c>] x # [0-6]: x = 10    [7]: x = 99   (optional format, e.g. `p/x mask`)
assign var = val          # mutate a variable across scoped ranks (alias: `set-var`)
display [expr]            # pin an expression to auto-evaluate on every stop (`undisplay <id|all>`)
until file:line           # run to location via a temporary breakpoint
x[/N[f][u]] addr          # raw memory viewer (`examine`; formats: x d u f c t; units: b h w g)
disas [N]                 # disassemble N instructions (default 16) at $pc, collapsed across ranks
regs [filter]             # cross-rank register view (alias: `registers`, `info regs`), highlighting diffs
locals                    # locals of the current frame    (auto-selects user frame if stopped in libc/MPI)
stats x                   # min/max/mean/sd, NaN/Inf ranks, sparkline
outliers x                # like stats, then defines and focuses $outliers (NaN/Inf or >3 sigma)
source file.c:50          # source with breakpoint (●) and stopped-rank (►N) markers
threads                   # per-rank thread mix: main / OpenMP / other / system
```

MPI progress threads and runtime helpers are hidden from stack trees by default;
`set show-system-threads on` shows them.

## 6. The terminal UI

The TUI starts the program at the beginning of `main` (C/C++) or the Fortran `program` rather than at `_start`; the same is available in the CLI with `set start-at-main on` or `start`. The key hints on the bottom row (`[c] Cont`, `[n] Next`, …) are mouse buttons: click them instead of pressing the key. The Source pane follows every stop (breakpoint, step, interrupt), even when the focused group is not the one that stopped.

`mpidbg run -- ...` opens the split-pane UI (stack tree, source, locals, rank/set bar, command line).

| Key | Action |
|---|---|
| `F5` / `F6` | continue / pause |
| `F10` / `F11` / `Shift-F11` | next / step / finish |
| `r` / `F4` | run to cursor line (`until <file>:<line>`) |
| `B` / `F7` | interactive breakpoints & watchpoints overlay (`Enter` jump, `d` delete, `a` break, `w` watch, `Esc` close) |
| `D` | disassembly around `$pc` overlay (`r` refreshes, `Esc` closes) |
| `R` | cross-rank registers overlay highlighting differences (`r` refreshes, `Esc` closes) |
| `F8` | message queues and deadlock analysis (`r` refreshes, `Esc` closes) |
| `H` / `F9` | memory / heap, allocation sites, and GPU memory overlay (`r` refreshes, `Esc` closes) |
| `Tab` | cycle panes |
| `Enter` | in the stack tree: focus the ranks of that node; in source: toggle breakpoint |
| `Space` | collapse/expand a stack-tree node (state survives refreshes) |
| `o` | on a variable: run `outliers` |
| `v` | on a variable: **Cross-Process Comparison** (histogram + per-rank table; `Tab` switches view, `s` sorts, `Enter` focuses the selected ranks, `Esc` closes) |
| `P` / `w` | on a variable in Locals: classify pointer (`ptrinfo`) / add write watchpoint (`watch`) |
| `:` | command line: every command from this guide works, including scopes |
| `q` | quit |

The mouse works for focus and selection.

### Key bindings

Defaults follow GDB: `c` continue, `n` next, `s` step, `f` finish, `p` pause (interrupt), `m` message
queues, `:` command prompt, `Tab` / `Shift-Tab` pane, `q` quit; the function keys (`F5`, `F10`, `F11`,
`Shift-F11`, `F6`, `F8`) work too. In the Locals pane: `o` outliers, `v` compare, `S` cross-rank stats.
The bottom bar shows the first key bound to each action and its buttons are clickable.

Rebind keys in `~/.config/mpidbg/keys.conf` (or the file named by `$MPIDBG_KEYS`):

```
# action = key[, key...]     replaces that action's bindings
next = j, F10
step = ctrl-s
unbind = F6
```

Actions: `continue interrupt next step finish msgq pane-next pane-prev command quit outliers compare stats`.
Keys: a character, `F1`..`F24`, `tab enter esc space up down left right pageup pagedown`, with
`ctrl-`/`shift-`/`alt-` prefixes. Problems in the file are listed in the console at startup.

## 7. Hybrid, GPU and Python programs

**OpenMP.** `@[0-3].omp print x` runs on each rank's OpenMP threads, `.main` on the main thread,
`.t4` on GDB thread 4. Works for `print`, `locals` and `bt`. Values that differ between threads
are shown as `t4=4, t5=5`.

**CUDA** (`cuda-gdb`) and **HIP/ROCm** (`rocgdb`). Kernel breakpoints work as usual; the focus line
shows device, SM/workgroup, warp/wave, lane and the active-lane mask. Switch focus with
`gpu block (1,0,0) thread (5,0,0)` (CUDA) or `gpu lane 5` (ROCm); scope it per rank with
`@[1] gpu lane 5`. Device-side faults are attributed to the offending rank. Verified on NVIDIA V100
and AMD MI250X.

**Python (`mpi4py`, CPython 3.12 / 3.13 / 3.14 / 3.14t).** Stack trees merge Python and native frames, so you see
`<module> → run → Solver.step → c_kernel → MPI_Allreduce`, with different Python call paths on
different ranks split into separate branches. CPython 3.13, 3.14, and free-threaded 3.14t read
`_PyRuntime.debug_offsets` dynamically (including worker-thread `co_tlbc` and tail-call interpreter frames);
CPython 3.12 uses fixed `x86_64` offsets. All four versions (`3.12`, `3.13`, `3.14`, `3.14t`) are exercised
live in CI by `tests/e2e_python_mpi.sh`. Unsupported CPython versions log a one-time warning (set
`MPIDBG_DAEMON_LOG` to see the daemon's log) and fall back to native frames.

**Architectures (`x86_64` and `aarch64`).** On Linux `x86_64` and Linux `aarch64`, stack sampling uses
the fast out-of-process `ptrace`/`.eh_frame` CFI unwinder (with frame-pointer fallback and
`rt_sigreturn` recovery) without spawning GDB per rank. On other non-`x86_64`/non-`aarch64` Linux
targets, or when `MPIDBG_FORCE_GDB_STACKS=1` is set, full multi-frame backtraces fall back to GDB
(bounded by `MPIDBG_MAX_GDB_PER_NODE`) with a one-time notice that reaches CLI output (`note: ...`),
the TUI log pane, and `--agent`/HTML digests (not only `MPIDBG_DAEMON_LOG`). A running rank is stopped
for the moment GDB needs to attach and read its stack, then runs on (on `x86_64` and `aarch64` too,
once the rank has a GDB: after a breakpoint, for example). A rank in the middle of a `next`, `step` or
`finish` is left alone, and `bt` says so. CI runs unit tests, the Open MPI scenario suite, and the
core CPU E2E suite on native `ubuntu-24.04-arm` runners (single node, 4 KB pages, no Slurm or GPU).
Set `MPIDBG_FORCE_GDB_STACKS=1` to force the GDB fallback path for testing.

**Fortran.** `gfortran`, Cray Fortran, Intel `ifx` (`2024.0.2` with Open MPI `5.0.11` and Intel MPI `2021.11`),
and NVIDIA `nvfortran` (`23.11-0` with Open MPI `5.0.11` `mpif.h` and NVHPC Open MPI `3.1.5`) have been
verified across DWARF locals/array inquiries, `run --msgq` (`use mpi` / `mpif.h` and `use mpi_f08`),
Fortran `ALLOCATE` heap tracking, and the pre-launch 8-byte default `INTEGER` guard (LLVM `flang` has
not been tested). Known GDB limitation: `nvfortran` pointer-to-section variables (`pview => line(2:4)`)
are mis-read by GDB 8.2 and 16. `run --msgq` intercepts the `mpi_x_`, `_f08_`, and Cray/Intel `_f08ts_`
bindings for `use mpi` / `mpif.h` and `use mpi_f08`, tracking point-to-point operations, `MPI_Probe`, `MPI_Sendrecv_replace`,
collectives (including `MPI_Scan`, `MPI_Exscan`, and `MPI_Reduce_scatter*`), collective MPI-IO (recorded on
`MPI_COMM_WORLD` when the file's group matches world's), one-sided RMA (including shared and dynamic windows),
persistent requests, and communicator constructors. Default `INTEGER` must be 4 bytes on 4-byte `MPI_Fint`
MPI builds; executables compiled with 8-byte default `INTEGER` (such as `-fdefault-integer-8` or `-s integer64`)
are detected via DWARF and refused before launch (set `MPIDBG_ALLOW_FORTRAN_INT8=1` to override when the
8-byte `INTEGER` code does not call MPI). `-fsecond-underscore` or upper-case symbol names are not intercepted.
If the tracker cannot find the MPI library's own routine (a Fortran MPI library loaded with `dlopen(RTLD_LOCAL)`)
it aborts the program with a message; run without `--msgq` in that case.

## 8. MPI message queues, collectives and deadlocks (`run --msgq`)

```
mqs         # per rank: pending sends, posted receives, unexpected messages, active collective, blocked-in call
deadlock    # wait-for graph + collective check; prints cycles, incomplete collectives, and parameter mismatches
```

`deadlock` handles `MPI_ANY_SOURCE` and `MPI_Waitany` correctly, defines `$deadlocked`, and also checks
active collectives across every communicator to report:
- `INCOMPLETE COLLECTIVE` — which ranks have entered a collective (`MPI_Allreduce`, `MPI_Barrier`, ...) and which member ranks of that communicator have not arrived yet.
- `COLLECTIVE PARAMETER MISMATCH` — conflicting collective function names, `root`, `datatype_size`, or `count` across ranks in the same communicator.

When `--msgq` is enabled, `mpidbg` also installs a synchronous `MPI_Comm_errhandler` that traps MPI runtime errors (`MPI_ERR_TRUNCATE`, `MPI_ERR_COUNT`, `MPI_ERR_TAG`) on the offending rank's live call stack *before* `MPI_Abort` unwinds user frames (set `MPIDBG_NO_ERRTRAP=1` to disable). An application that installs `MPI_ERRORS_ARE_FATAL` itself with `MPI_Comm_set_errhandler` (C, or Fortran 77 / `use mpi`) keeps the trap: the tracker substitutes its own handler for that request, and both end the job. `MPI_ERRORS_RETURN` and the application's own handlers are passed through unchanged, so an error the application handles itself is not trapped.

## 9. Communicators, Cartesian grids, RMA windows (`run --msgq`)

Name your communicators with `MPI_Comm_set_name` and the debugger can use them:

```
comms                          # list communicators, sizes, member world ranks, Cartesian shapes, RMA windows
comms translate ocean 3        # communicator rank 3 of 'ocean' -> world rank
comms translate world 7        # world rank 7 -> its rank (and grid coordinates) in every communicator

focus comm('ocean')[0..3]      # communicator-relative ranks
@cart[*, 0] bt                 # boundary slice of the Cartesian grid: second coordinate = 0
defset $edge cart('grid')[0, *] + cart('grid')[*, 0]
```

`comm('name')` is all members; `[..]` selects by rank *in that communicator*. `cart[..]` takes one
selector per dimension: `*`, an index, or `a..b`. Without a name, `cart` needs exactly one Cartesian
communicator. Several communicators sharing a name (e.g. one per `MPI_Comm_split` colour) are combined,
so `comm('row')[0]` is the first member of every row. Unnamed communicators appear as `comm#xxxx`.
Tracked: `MPI_Comm_dup/split/split_type/create/create_group`, `MPI_Cart_create/sub`, `MPI_Comm_set_name`,
`MPI_Win_create/allocate/free/set_name`. Cartesian grids up to 4 dimensions. Scopes with spaces
(`@cart[*, 0] bt`) are fine; the scope ends at the first space outside brackets and quotes.

## 10. Distributed arrays: stitch, view, filter, export

For a block-decomposed array (each rank owns a block plus halo cells), `array` reads every rank's block and
stitches the global array, stripping halos:

```
array u local=5x6 halo=1 grid=cart('grid')                    # heatmap of the whole domain
array u local=5x6 halo=1 grid=4x4 view=stats                  # min/max/mean/NaN/Inf (grid=PxQ: ranks row-major)
array u local=5x6 halo=1 grid=cart('grid') where=nan          # which cells are NaN: "1 cell(s) match; first: (7, 9)"
array u local=5x6 halo=1 grid=cart('grid') where='$val>1e5'   # highlight cells above a threshold
array u local=5x6 halo=1 grid=cart('grid') save=u.npy         # NumPy .npy (or .csv) of the stitched array
array '&fields::u(0,0)' local=6x5 halo=1 grid=cart('grid') order=f   # Fortran module array, column-major
```

- `local=` is each rank's *allocated* shape in index order, halo included; `halo=H` cells are stripped on every side.
- `order=c` (default) is C row-major, `order=f` Fortran column-major. For Fortran pass the address of the first
  element (`&u(1,1)`, or `&module::u(0,0)` for module variables).
- `grid=cart('name')` takes block positions from the named `MPI_Cart_create` communicator (needs `run --msgq`);
  `grid=PxQ[xR]` places rank `r` at row-major coordinates. `map=1,0` assigns array dimensions to other grid dimensions.
- `type=f64|f32|i32|i64`; 3-D arrays show slice `slice=k` of the last dimension (default: middle).
- `sub=r0:r1[:step],c0:c1[:step]` (aliases: `roi=`, `range=`) extracts a strided sub-region before rendering or exporting.
- `diff=<expr2>` stitches a second array expression with the same layout and displays `expr - expr2` with `max_abs`, coordinates, L2 norm, and non-zero count.
- `view=table` prints values, `view=stats` only the summary. Large domains are block-averaged to fit the screen.
- Ranks must be stopped. Cells of missing blocks are NaN and reported as `MISSING BLOCKS`.

## 11. Comparing two runs (`job`, `compare`)

Run two jobs side by side (different rank counts, decompositions or builds) and find where their
results first differ:

```
job $a run --msgq mpirun -np 4 ./app     # start a named job; it becomes the active session
break solve_step
continue
job $b run --msgq mpirun -np 8 ./app
break solve_step
continue
job                                      # list jobs (* = active); `job $a` switches back
compare $a $b u local=10x10 halo=1 grid=cart('grid') b:local=6x10 eps=1e-6 steps=50 at=g_step
```

`compare` stitches `u` in each job exactly like `array` (so each job may use its own
`b:local=`, `b:grid=`, `b:halo=`, `b:order=` or `b:expr=`), requires equal global shapes, and
reports cells where `|a-b| > eps` (NaN against a number counts as a difference). With
`steps=N` it continues both jobs to the next breakpoint after each clean comparison, up to N
times, and stops at the first divergence, printing the step number, the differing `(i, j)` cells
and the optional `at=<expr>` value (e.g. the timestep counter) from each job. Without a `$`,
`compare <expr>` is still the cross-rank `stats` alias.

## 12. Memory problems (`run --heap`, `run --heap-check`, `run --mem-threshold`, `run --sanitizers`, `run --gpu-memcheck`)

```
heap                  # per-rank live/peak/cumulative heap & RSS sparkline; flags single-rank leaks and top site
heap sites            # top allocation call sites across ranks with [RANK-ASYMMETRIC LEAK?] detection & call chains
heap gpu              # per-device CUDA/HIP GPU memory usage & top host allocation sites (`cudaMalloc*`/`hipMalloc*`)
heap enable [spec]    # inject heap tracker into already-running/attached ranks without LD_PRELOAD (GDB dlopen + PLT/GOT patch)
heap suppress [add|list|clear|save]   # manage heap error & exit leak suppression rules live
heap custom-alloc [add|list|clear]    # credit custom pool/arena wrappers to their callers
ptrinfo <expr>        # classify a pointer across all ranks (null/live heap/freed heap/fencepost/stack/global/mapped/gpu), flagging dangling & mismatched pointers
mem-threshold 85%     # arm or update the pre-OOM guard (percent of cgroup/node RAM, absolute e.g. 8G, :warn, or off)
sanitizers            # ASan/UBSan and CUDA compute-sanitizer findings de-duplicated across ranks, with rank sets
```

- **Preloaded heap error checking without a rebuild (`run --heap-check <SPEC>`):**
  - `fast`: front/rear fenceposts, invalid-free & double-free detection with alloc/free stacks.
  - `balanced`: adds blank (`0xCC`) / free-poison (`0xDD`) fill patterns, free quarantine, and periodic use-after-free write & fencepost consistency checks (`interval=256`).
  - `thorough`: adds hardware `PROT_NONE` guard pages (`guard-after`) and `free-protect` (`mprotect(PROT_NONE)` on freed blocks) with safe `vm.max_map_count` budgeting so user allocations trigger immediate hardware `SIGSEGV` upgraded to `GUARD_PAGE_OVERFLOW`/`FREE_PROTECT_UAF` with allocation and free stacks.
  - Modifiers may be comma-combined: e.g. `--heap-check guard-before`, `--heap-check balanced,interval=32`, `--heap-check thorough,free-protect`.
  - **Measured overhead (x86_64 Linux, GCC 12.3, ns per `malloc`/`free` pair — tight loop / 50k-live churn):** no shim `13 / 54`, `--heap` `137 / 384`, `fast` `206 / 565`, `balanced` `256 / 723`, `thorough` `6,798 / 2,186` (guard-page `mmap`/`mprotect` path).
- **Heap error & leak suppressions (`--heap-suppress <RULE_OR_FILE>`, `MPIDBG_HEAP_SUPPRESS`):**
  - Suppress noisy MPI/library findings by function (`func:opal_*`), file/line (`file:legacy.c:42`), allocation/free/detect site (`alloc:helper_alloc`, `free:...`), or error kind (`DOUBLE_FREE:func:legacy_free`, `LEAK:alloc:opal_*`). Pass inline rules or a `#`-commented file path (`file:<path>`, `@<path>`, or a path containing `/`; bare names are always parsed as rules even if a file of that name exists in the working directory). In `MPIDBG_HEAP_SUPPRESS`, separate multiple entries with `;` or newline (not `:`). Software `--heap-check` stops matching a suppression auto-resume cleanly.
- **Custom allocators, `mmap`/`munmap`, C++ & Fortran (`--heap-custom-alloc <fn1,fn2>`):**
  - Attribute custom pool/arena wrappers directly to their callers (`--heap-custom-alloc my_arena_alloc`). Anonymous writable `mmap`/`munmap` allocations are tracked automatically under `--heap`, alongside C++ `operator new`/`new[]`/`std::vector` and Fortran `ALLOCATE`/`DEALLOCATE`. When `mmap` tracking is enabled, `mpidbg` sets `OMPI_MCA_memory=^patcher` and `UCX_MEM_MMAP_HOOK_MODE=none` (unless already set in your environment) so Open MPI / UCX do not binary-patch `mmap`/`munmap` past `LD_PRELOAD`. On RDMA/InfiniBand fabrics where MPI relies on those hooks for registration-cache invalidation on `munmap`, set `MPIDBG_HEAP_TRACK_MMAP=0` to disable `mmap` tracking and leave MPI/UCX memory hooks untouched.
- **Attached & statically linked jobs without `LD_PRELOAD`:**
  - **Live attach:** `mpidbg attach --job <ID> --heap` (or interactive `heap enable`) dynamically injects `libmpidbg_heap_tracker.so` via GDB inferior call + ELF PLT/GOT hot-patching; allocations predating attach are safely ignored on `free()` and flagged as untracked in reports. Because libc is not rewired wholesale, only its `free` and `realloc` entries are redirected, so that libc routines that grow or release an application block (`getline`, `getdelim`, `reallocarray`, `argz_add`) work with the fenced blocks of a check spec; libraries loaded after attach are not patched.
  - **Static / no-preload builds:** Link with `$(mpidbg heap-link-flags)` (embeds `libmpidbg_heap_tracker_static.a` using GNU ld `--wrap=malloc,...`), then run with `run --heap` (preload is automatically skipped); `--heap-check` works the same way, with libc's `free`/`realloc` redirected as for live attach.
- **GPU memory debugging (`--heap`, `heap gpu`, `--gpu-memcheck[=TOOL]`):**
  - Under `--heap`, CUDA (`cudaMalloc*`, `cudaMallocAsync`, `cudaMallocManaged`, `cudaMallocHost`, `cudaHostAlloc`, `cudaFree*`, `cudaFreeAsync`, and driver API `cuMemAlloc`/`cuMemAlloc_v2`/`cuMemFree`/`cuMemFree_v2`; compile with `nvcc -cudart shared`, verified on NVIDIA V100 / CUDA 12.3) and HIP (`hipMalloc*`, `hipMallocAsync`, `hipHostMalloc`, `hipFree`, `hipFreeAsync`, `hipHostFree`, `hipFreeHost`; verified on AMD MI250X / ROCm 6.3.4) allocations are tracked per device and by host call site with zero compile-time GPU dependency, and `ptrinfo <dev_ptr>` classifies GPU pointers with host allocation stacks.
  - Launch with `run --gpu-memcheck` (default `memcheck`, or `--gpu-memcheck=racecheck|initcheck|synccheck`) to wrap ranks under NVIDIA `compute-sanitizer` (CUDA 12+) and aggregate identical kernel out-of-bounds/race/init findings across ranks in the digest. The crash guard stays active under `--gpu-memcheck`; `--heap`/`--heap-check` is disabled (with a startup notice) because `compute-sanitizer` wraps the target process directly.
- **Offline exit leak report (`--offline` / `--agent` with `run --heap`):**
  - On completed jobs, produces a size-bounded **Memory Leak Report at Exit** grouped by rank, allocation location, and call path (plus GPU leaks when present), and exports RFC-4180 CSV (`<base>.leaks.csv` or `--leak-report-csv <FILE>`). Control limits with `--leak-report-top-ranks`, `--leak-report-top-locations`, and `--leak-report-top-call-paths`.
- **Pre-OOM guard & tracker limits:** Launch with `run --heap --mem-threshold 85% -- ...` (or an absolute byte limit like `--mem-threshold 16G` or `--mem-threshold 80%:warn`) to stop the job before the OS OOM-killer terminates it; in `--offline` / `--agent` mode the digest includes the rank heap summary and top leaking allocation sites. Set `MPIDBG_HEAP_SITES=0` to keep only the lightweight raw counters when call-site attribution is not needed. Call sites are found by walking frame pointers: build the application (and the libraries whose allocations matter) with `-fno-omit-frame-pointer`, or the sites are fragmented or wrong. At most 131,072 live allocations are remembered per rank, and in practice about 115,000 (the table has a bounded probe length): under `--heap` an allocation beyond that is counted in the totals but not attributed to a site, and under `--heap-check` it is handed to the program as an ordinary unchecked block (one `live-allocation table is full` note on stderr per rank), so a correct program with more live blocks keeps working but is no longer fully checked and a `free()` of a pointer the table does not know is passed to glibc without error checks and 4,096 sites are kept (the one with the fewest live bytes is replaced when the table is full). A memory-threshold stop pauses every rank of the node and marks them all as faulting; the digest then inspects a spread of at most `MPIDBG_REP_THRESHOLD` of them (default 16; `0` = all) so that the diagnosis does not itself need a debugger per rank on a node that is out of memory. The percentage threshold is measured against the nearest memory-limited cgroup of the daemon (a Slurm job's limit), not the node, and leaves out inactive file cache.

Build the application with `-fsanitize=address` (or `undefined`) for `--sanitizers`.

## 13. Troubleshooting

- **Ranks never reach `main` / launch times out:** check the launcher works without mpidbg first.
  Under Slurm use `srun --overlap` when nesting inside an allocation; some Cray systems also require `--exclusive`
  for multi-node nested steps.
- **Job lost when SSH drops:** run long sessions with `sbatch` plus `--offline` (or inside `tmux`).
- **Breakpoints stay pending / wrong lines:** build with `-g`; some compilers need DWARF 4 for old GDB.
  Ancient GDB (< 8) is not supported.
- **`run --msgq` fails to build the tracker:** `mpicc` for the job's MPI must be on `PATH`.
- **`mpi4py` job crashes at start under mpidbg:** make sure you have a build containing the crash-guard
  fix (it must locate `MPI_Init_thread` in a privately loaded libmpi).
- **AMD ROCm / Cray MPICH:** do not set `MPICH_GPU_SUPPORT_ENABLED` unless GTL is loaded.

## 14. Scenario suite

`tests/scenarios/` holds small buggy MPI programs with scripted sessions and the behaviour mpidbg must show (crashes, hangs, deadlocks, mismatched collectives, NaN divergence, and CUDA kernel faults/hangs/divergence); see its README. Run with `tests/run_scenarios.sh` (the `gpu_*` ones need a GPU node).

`outliers` flags NaN/Inf ranks and values more than 3 sigma from the mean; for jobs of up to 16 ranks it also flags a minority of ranks that differ from the median (median/MAD), since 3 sigma cannot fire with so few ranks. When a rank is interrupted on the host while a CUDA kernel is still running on the device (for example inside `cudaDeviceSynchronize`), `gpu` and `bt` switch to and show that kernel.

## 15. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| **Debugger & launcher** | | |
| `MPIDBG_GDB` | auto-select | Path to `gdb`, `cuda-gdb`, or `rocgdb` to run for target ranks. |
| `MPIDBG_RR_GDB` | `gdb` | GDB binary (>= 11) used for `mpidbg replay` with `rr`. |
| `MPIDBG_RR_RECORD_FLAGS` | unset | Extra flags passed to `rr record`. |
| `MPIDBG_MPICC` | `mpicc` / `cc` | MPI C compiler wrapper used to build the `--msgq` PMPI tracker. |
| `MPIDBG_COMPUTE_SANITIZER` | `compute-sanitizer` | Path to NVIDIA `compute-sanitizer` for `run --gpu-memcheck`. |
| `MPIDBG_DEBUGINFOD` | unset (disabled) | When set, leaves `debuginfod` enabled in spawned GDB processes. |
| `MPIDBG_FORCE_GDB_STACKS` | unset | Force GDB-based stack unwinding on Linux `x86_64`/`aarch64` instead of the fast native `.eh_frame` unwinder. |
| **Paths & logging** | | |
| `MPIDBG_CACHE_DIR` | `$XDG_CACHE_HOME/mpidbg` | Private (`0700`) cache directory for compiled `--msgq` trackers. |
| `MPIDBG_RUNTIME_DIR` | `$XDG_RUNTIME_DIR/mpidbg` | Private (`0700`) directory for session/daemon Unix sockets (never `chmod`-ed). |
| `MPIDBG_LIBEXEC_DIR` | auto | Override directory containing preload shims (`libmpidbg_*.so`). |
| `MPIDBG_DAEMON_LOG` | unset | Enable daemon diagnostic logging (file prefix when set to a path). |
| **Scale & timeouts** | | |
| `MPIDBG_MAX_GDB_PER_NODE` | `32` (`0` = unlimited) | Max concurrently attached idle GDB sessions per node (LRU eviction above cap). |
| `MPIDBG_GDB_ATTACH_PAR` | cores (`4..=16`) | Max simultaneous GDB spawns/attaches per node. |
| `MPIDBG_REP_THRESHOLD` | `16` (`0` = all) | Max representative ranks inspected in `why-diverged` / `--agent` digests. |
| `MPIDBG_STARTUP_TIMEOUT` | `20` s | Timeout waiting for launched ranks to reach the initial stop barrier. |
| `MPIDBG_INIT_WAIT` | `300` s | Max wait for ranks to finish `MPI_Init` before hang analysis starts. |
| `MPIDBG_GDB_ATTACH_TIMEOUT_SECS` | `45` s | Bounded timeout for `-target-attach` (force-kills hung GDB). |
| `MPIDBG_GDB_DETACH_TIMEOUT_SECS` | `15` s | Bounded timeout for `-target-detach`. |
| `MPIDBG_INFERIOR_CALL_TIMEOUT_SECS` | `6` s | Bounded timeout for inferior function calls (e.g. `heap enable`). |
| **Safety & triage** | | |
| `MPIDBG_START_AT` | `mpi-init` | Default initial stop point (`mpi-init`, `main`, or `hold`). |
| `MPIDBG_NO_CRASH_GUARD` | unset | Set to `1` to disable preloading `libmpidbg_crash_guard.so`. |
| `MPIDBG_NO_LINEBUF` | unset | Set to `1` to keep default libc full buffering on piped `stdout` instead of line-buffering `printf` output while stepping. |
| `MPIDBG_NO_ERRTRAP` | unset | Set to `1` to disable synchronous `MPI_Comm_errhandler` trapping under `--msgq`. |
| `MPIDBG_NO_ARGCHECK` | unset | Disable extra invalid-argument checks in the `--msgq` PMPI tracker. |
| `MPIDBG_ALLOW_FORTRAN_INT8` | unset | Set to `1` to bypass the pre-launch DWARF refusal for 8-byte default `INTEGER` Fortran binaries. |
| **Memory & heap** | | |
| `MPIDBG_HEAP_SUPPRESS` | unset | Suppression rules (`;` or newline separated) for `--heap` / `--heap-check`. |
| `MPIDBG_HEAP_SITES` | `1` | Set to `0` to collect raw heap counters without frame-pointer call sites. |
| `MPIDBG_HEAP_TRACK_MMAP` | `1` | Set to `0` to disable anonymous `mmap`/`munmap` tracking (keeps MPI/UCX hooks untouched). |

## 16. VS Code Remote-SSH & DAP (`mpidbg dap`)

`mpidbg dap` runs a Debug Adapter Protocol server over stdio (`Content-Length`-framed JSON), letting
VS Code drive MPI jobs over **Remote-SSH** with zero X11 forwarding. The companion extension lives
in [`editors/vscode/`](../editors/vscode/) (`extensionKind: ["workspace"]`, so it runs next to
`mpidbg` on the remote cluster host while rendering source and webview panels locally).

```bash
cd editors/vscode
npm install && npm run compile && npm test
npm run package   # builds mpidbg-vscode-0.1.0.vsix; install on the Remote-SSH host
```

Example `.vscode/launch.json` configurations:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "type": "mpidbg",
      "request": "launch",
      "name": "mpidbg: Launch with mpirun",
      "launcher": "mpirun",
      "ranks": 4,
      "program": "${workspaceFolder}/app",
      "cwd": "${workspaceFolder}",
      "msgq": true,
      "stopOnEntry": true
    },
    {
      "type": "mpidbg",
      "request": "launch",
      "name": "mpidbg: Launch in existing Slurm job",
      "launcher": "srun",
      "launcherArgs": ["--jobid=123456", "--overlap"],
      "ranks": 4,
      "program": "${workspaceFolder}/app",
      "msgq": true
    },
    {
      "type": "mpidbg",
      "request": "launch",
      "name": "mpidbg: Submit new Slurm job (srun)",
      "launcher": "srun",
      "launcherArgs": ["-p", "cpu", "-N", "1", "-t", "00:15:00"],
      "ranks": 4,
      "program": "${workspaceFolder}/app",
      "msgq": true
    },
    {
      "type": "mpidbg",
      "request": "attach",
      "name": "mpidbg: Attach to Slurm job",
      "slurmJob": 123456
    },
    {
      "type": "mpidbg",
      "request": "attach",
      "name": "mpidbg: Inspect ELF core dumps",
      "core": {
        "program": "${workspaceFolder}/app",
        "cores": ["${workspaceFolder}/cores"]
      }
    }
  ]
}
```

- **Standard DAP features:** source & function breakpoints (including conditional breakpoints),
  single-rank (`singleThread`) or focused-set stepping (`next`/`stepIn`/`stepOut`/`continue`),
  per-rank & rank-collapsed locals, registers, disassembly, hover evaluation, and full `mpidbg`
  command execution in the Debug Console (`ranks`, `focus`, `why-diverged`, `deadlock`, `array`, ...).
- **Custom MPI panels (Activity Bar → mpidbg MPI):**
  - **Parallel Stack Tree** (`mpidbg/stackTree`) — merged call paths with rank-count bars,
    divergence badges, pset focus pills, and click-to-jump-to-source.
  - **Cross-Rank Sparklines** (`mpidbg/sparklines`) — numeric locals and watched expressions with
    inline SVG sparklines (amber outliers, red NaN/Inf markers) and **Focus Outliers**.
  - **MPI Message Queues** (`mpidbg/messageQueues`) — SVG wait-for deadlock graph, collective
    mismatch / incomplete collective alerts, pending queue table, and **Focus Deadlocked**.
- **Remote settings:** `mpidbg.binaryPath` (default `"mpidbg"`) and `mpidbg.extraArgs`.
