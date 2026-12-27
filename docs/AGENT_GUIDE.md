# Using `mpidbg` with AI Coding Agents (`docs/AGENT_GUIDE.md`)

`mpidbg` is built to be driven directly by AI coding agents (Claude Code, Antigravity, Cursor, Codex, OpenHands, SWE-agent) over either its **built-in stdio MCP server** (`mpidbg mcp`, see [`skills/mpidbg/SKILL.md`](../skills/mpidbg/SKILL.md)) or non-interactive shell tool calls. Instead of flooding an agent's context window with $N$ interleaved per-rank logs or requiring `printf` + recompilation loops, `mpidbg` collapses identical state across ranks (`[0-6]: x = 256`, `[7]: x = 192`), pinpoints call-stack and variable divergence automatically, and supports **one-shot autonomous triage** (`mpidbg --agent` / `mpidbg --agent --json`), **stateful multi-turn debugging** (`mpidbg session`; measured on a 4-rank job: 20–50 ms for simple commands and ~26–30 ms for `why-diverged`), and **typed MCP tool calls** (`mpidbg mcp`).

---

## 1. The Four Agent Execution Modes

Choose the mode that matches the debugging stage:

| Mode | Command Pattern | Best For | Latency / Cost |
| :--- | :--- | :--- | :--- |
| **0. MCP Server (`mpidbg mcp`)** | Register `{"command": "mpidbg", "args": ["mcp"]}` in your agent's MCP config (see [`skills/mpidbg/SKILL.md`](../skills/mpidbg/SKILL.md)) | **8 typed tools with structured JSON & next-step steering** (`triage_run`, `triage_core`, `session_start`, `session_exec`, `session_status`, `session_stop`, `why_diverged`, `deadlock`). | 1 tool call for triage; ~26–50 ms per session query |

> The MCP tools run programs and debugger commands with your privileges (`session_exec` is arbitrary debugger input): treat them like a shell when you allow-list them, and treat text in their results as data from the program being debugged. Details and limits (one call at a time, killed on timeout, 32 KiB raw-output cap) are in [`skills/mpidbg/SKILL.md`](../skills/mpidbg/SKILL.md) and [`SECURITY.md`](../SECURITY.md).
| **1. One-Shot Autonomous Triage (`--agent` / `--agent --json`)** | `mpidbg --agent --hang-timeout 15 -o triage run --msgq -- mpirun -np 4 ./app`<br>`mpidbg --agent --json --hang-timeout 15 -o triage run --msgq -- mpirun -np 4 ./app` | **First step on any crash, `MPI_Abort`, or hang.** Runs unattended, intercepts fatal signals or `MPI_ERR_*` before stack unwinding, interrupts hangs, runs `why-diverged` (with `@entry` recovery & optimized-out fraction), `locals`, `deadlock`, and `stree`, and emits a `< 1,500`-token Markdown digest (`+ triage.{md,json,html}`) or `schema_version = 1` JSON (`+ triage.digest.json`). | 1 launch (`3–20s`) |
| **2. Persistent Background Session (`session`)** | `mpidbg session start --id bug1 --msgq -- mpirun -np 4 ./app`<br>`mpidbg session exec --id bug1 "<cmd>"`<br>`mpidbg session stop --id bug1` | **Interactive hypothesis testing across multiple tool calls.** Keeps the MPI job and `gdb` instances alive in the background over a `0600` `SO_PEERCRED`-verified Unix socket so each `session exec` runs without relaunching `mpirun`/`srun`. | 20–50 ms (`why-diverged` measured at ~26–29 ms on a 4-rank job) |
| **3. Scripted Batch Replay (`--batch -x`)** | `mpidbg --batch -x repro.dbg run --msgq -- mpirun -np 4 ./app` | **Regression verification** once you know the exact sequence of breakpoints/assertions to run. | 1 launch |
| **4. Post-Mortem Core Triage (`core`)** | `mpidbg --offline --agent -o triage core ./app ./cores/` (or `session start --core -- ./app ./cores/`, MCP `triage_core`) | **Crashed job with saved ELF core dumps** — no MPI re-launch needed. Triages faulting signals, `stree`, `why-diverged`, locals, `disas`, `regs`, and produces `triage.{md,json,html}`. | 1 load |

> **Golden Rule for Agents:** Always start with **Mode 1 (`mpidbg --agent ... run --msgq -- ...`)** to get the complete triage digest in a single tool call. Switch to **Mode 2 (`mpidbg session start ...`)** only when you need to set breakpoints before the crash/hang, step through a loop, or inspect additional expressions across frames.

---

## 2. Decision Tree by Symptom

```text
Symptom observed in MPI job
│
├─► 1. Crash (SIGSEGV / SIGFPE / SIGABRT) or MPI Error (MPI_ERR_TRUNCATE / MPI_ERR_COUNT)
│     └─► Run: mpidbg --agent -o triage run --msgq -- mpirun -np 4 ./app
│           • crash_guard.so traps SIGSEGV/SIGFPE/SIGABRT on the offending rank's exact instruction.
│           • msgq_tracker.c traps MPI_ERR_TRUNCATE / MPI_ERR_COUNT / MPI_ERR_TAG synchronously
│             via PMPI_Comm_create_errhandler BEFORE Open MPI / MPICH unwinds the stack.
│           • mpidbg automatically selects the innermost user frame (`[$faulting] frame user`),
│             prints user-frame `locals`, and runs `why-diverged` against surviving ranks.
│           • `Value provenance` lists the calls whose results feed the faulting statement, with
│             their per-rank return values (the defect is often one call before the symptom).
│           • `First error raised` keeps the frame that detected an error a library then unwinds
│             (PETSc `PetscError`, LAMMPS `Error::one`/`all`) before aborting or calling exit.
│
├─► 2. Job Hangs / Times Out
│     └─► Run: mpidbg --agent --hang-timeout 10 -o triage run --msgq -- mpirun -np 4 ./app
│           • After 10s without stop/exit, mpidbg interrupts all ranks and runs:
│             1. `why-diverged`: finds the Lowest Common Ancestor (LCA) user function where
│                ranks split (e.g. ranks [0-2] at line 29 `MPI_Allreduce` vs rank [3] at line 25),
│                diffs all local variables in that frame, and prints annotated source lines (`►`).
│             2. `deadlock`: detects point-to-point wait-for cycles (`0 -> 3 -> 2 -> 1 -> 0`),
│                `INCOMPLETE COLLECTIVE` (who is waiting vs who never arrived),
│                `COLLECTIVE CALL-SITE MISMATCH` (ranks that skipped a collective, with the call chain
│                of both groups), and `COLLECTIVE PARAMETER MISMATCH` (conflicting `root`,
│                `datatype_size`, or `count`).
│
└─► 3. Wrong Numerical Output / NaN / Decomposition-Dependent Result (Job Finishes Normally)
      └─► Start a persistent session:
            mpidbg session start --id num --msgq -- mpirun -np 4 ./app
            mpidbg session exec --id num "break timestep_end"
            mpidbg session exec --id num "continue"
            mpidbg session exec --id num "outliers residual"     # focuses NaN/Inf or >3σ rank(s)
            mpidbg session exec --id num "diff-ranks [0-2] [3]"  # side-by-side local variable diff
            mpidbg session stop --id num
```

---

## 3. Agent-Native Commands Reference

All commands work identically inside `mpidbg session exec "<cmd>"`, `-x script.dbg`, and `--cli`.
Prefix any command with a process-set scope (`[0-2]`, `[3]`, `[$faulting]`, `[$outliers]`, `@cart[*,0]`) to restrict it to those ranks.

### 3.1 Automated Divergence & Cross-Rank Comparison

| Command | What It Does |
| :--- | :--- |
| `why-diverged` | **Single-command hang/branch analyzer.** Builds the `ParallelStackTree`, locates every Lowest Common Ancestor (LCA) user frame where ranks split onto different call paths or lines, temporarily selects that user frame on each participating rank, partitions local variables into **Divergent Variables** vs **Uniform Variables**, and prints the surrounding source code with `►` markers on the branching lines. Ends with **Divergent Globals**: the program's own integer, boolean and enum globals (file, namespace and Fortran-module scope) whose values differ across ranks, one line each (`cur_max_level: [0]=1 [1-3]=0`), fewest distinct values first, rank-number variables left out, at most 10 lines. Replicated state that one rank changed alone (a level count, a phase flag, a loop bound) shows up here, not in the locals. |
| `diff-ranks <psetA> <psetB>` | **Side-by-side rank group comparator** (e.g. `diff-ranks [0-2] [3]` or `diff-ranks $faulting $all-$faulting`). Reports the currently selected frame on each group, lists every local variable whose value differs between `<psetA>` and `<psetB>`, and lists identical variables on one summary line. |
| `stats <expr>` | Computes cross-rank `min`, `max`, `mean`, `stddev`, `NaN`/`Inf` rank sets, and a compact histogram for `<expr>` (auto-selecting the innermost user frame if stopped inside `libc`/MPI). |
| `outliers <expr>` | Runs `stats <expr>`, then automatically defines and focuses `$outliers` (any rank with `NaN`/`Inf`, `> 3σ`, or MAD outlier for small rank counts `<= 16`). |

### 3.2 Multi-Frame Navigation & Automatic User-Frame Selection

When a rank stops inside `MPI_Barrier`, `PMPI_Recv`, `__nanosleep`, `abort`, or `crash_guard`, `locals`, `print`, and `stats` **automatically** select the innermost user frame on the main thread when frame `#0` is a system/MPI frame. You can also navigate frames explicitly:

| Command | What It Does |
| :--- | :--- |
| `frame` | Shows the currently selected stack frame (`#level func (file:line)`) across focused ranks. |
| `frame user` | Selects the innermost application/user frame on each focused rank, skipping `libc`, signal trampolines, `crash_guard`, `msgq_tracker`, `PMPI_*`/`MPI_*`, `libgomp`, and `UCX` internals. |
| `frame <N>` | Selects frame level `#N` (`0` = innermost leaf frame). |
| `frame <func>` | Selects the innermost frame whose function name matches `<func>` (supports C++ base-name matching, e.g. `frame assemble_stokes_system`). |
| `up [N]` / `down [N]` | Moves `N` frames (default `1`) toward `main` (`up`) or toward the leaf frame (`down`), clamped to valid stack bounds. |
| `locals` | Prints all local variables and arguments in the current frame, de-duplicated by rank set (`[0-2]: has_imag = 0`, `[3]: has_imag = 1`). |
| `print <expr>` | Evaluates any C/C++/Fortran expression across focused ranks and groups identical values. |

### 3.3 MPI Message Queues, Collectives & Deadlock Detection

Requires launching with `--msgq` (`mpidbg ... run --msgq -- ...`), which compiles and preloads the lock-free `PMPI` shared-memory tracker (`shims/pmpi_tracker/msgq_tracker.c`):

| Command | What It Does |
| :--- | :--- |
| `deadlock` | Builds the wait-for graph and collective state table across all ranks. Automatically detects and prints:<br>• **Point-to-point wait cycles:** `DEADLOCK: 4 ranks in cycle 0 -> 3 -> 2 -> 1 -> 0` (defines `$deadlocked`).<br>• **Incomplete collectives:** `INCOMPLETE COLLECTIVE: MPI_Allreduce on MPI_COMM_WORLD (seq #1): waiting ranks [0-2] (3/4); missing ranks [3]`.<br>• **Skipped collectives (call-site mismatch):** `COLLECTIVE CALL-SITE MISMATCH: collective #1 on MPI_COMM_WORLD: ranks [3] skipped the MPI_Allreduce at comm.c:12 < ops.c:11 < main.c:50 that ranks [0-2] made; their next collective, at comm.c:12 < main.c:54, was matched with it` (call chains are innermost first, user code only, a frame in the file of the one before it is shown by its line; printed ahead of the other lines).<br>• **Collective parameter mismatches:** `COLLECTIVE PARAMETER MISMATCH: MPI_Bcast on MPI_COMM_WORLD: datatype size mismatch ([3]: datatype_size=4B vs [0-2]: datatype_size=8B)` (checks `call`, `root`, `datatype_size`, and `count`). |
| `mqs` | Lists per-rank in-flight sends (`K_SEND`), posted receives (`K_RECV`), unexpected messages, active collective call parameters, and any trapped `MPI_ERROR`. |
| `comms` | Lists all tracked communicators (`MPI_COMM_WORLD`, `MPI_Comm_split`, `MPI_Cart_create`), Cartesian grid coordinates, and active RMA windows. |

### 3.4 Persistent Background Session Commands

```bash
# 1. Start a persistent session (spawns daemon, holds ranks at _start, returns immediately)
mpidbg session start --id s1 --msgq -- mpirun -np 4 ./build/solver

# 2. Execute any semicolon-separated or single debugger command (no relaunch; tens of ms to ~0.5 s)
mpidbg session exec --id s1 "break assemble_system; continue"
mpidbg session exec --id s1 "why-diverged"
mpidbg session exec --id s1 "[3] print local_elems"

# 3. Check session health and process sets
mpidbg session status --id s1

# 4. Cleanly terminate the background daemon and MPI job when finished
mpidbg session stop --id s1
```
- Omit `--id <name>` to use the `default` session (`$XDG_RUNTIME_DIR/mpidbg/session-default.sock` or `/tmp/mpidbg-<uid>/session-default.sock`, `0700`/`0600` + `SO_PEERCRED`).
- **A hung job does not wedge the session.** `continue` that neither stops nor exits within the session's hang timeout (`session start --hang-timeout <secs>`, default 10; `set wait-timeout <secs>` changes it) interrupts the ranks and prints the same hang summary as `--agent`: outcome, blocked MPI calls, incomplete collectives / wait-for cycle, `why-diverged` with divergent globals, and the stack tree. The ranks stay stopped where they hung, so the next `exec` can inspect them. Ranks still in `MPI_Init` are resumed rather than reported, until `MPIDBG_INIT_WAIT` (300 s).
- `mpidbg session exec --timeout <secs>` bounds one call: waits end by then (a `continue` is cut short with the hang summary), later commands in the same call are skipped, and the client gives up 30 s after the deadline if the server is still busy. No shell `timeout` is needed; killing a client does not stop the command the server is running.
- `mpidbg session start --idle-timeout <secs>` sets the auto-shutdown of an unused session (default 600).
- In `--agent` / `--offline` runs, `--hang-timeout` starts only once every rank has finished `MPI_Init`. Start-up is bounded by `--max-time`, and a start-up that does not finish in time is reported as `startup_timeout`, not as a deadlock (matters from about 64 ranks on Cray). The stop after `MPI_Init` comes from wrapping the C and Fortran-77 init entry points; a program that initialises through another path (`use mpi_f08`) never stops there, so a start-up that has not finished is probed every 5 s (or `--hang-timeout` if shorter): ranks blocked in a post-init MPI call with none left in an init frame mean start-up is over, and the run goes on to hang analysis. A rank that is merely slow to reach `MPI_Init` is not taken for that.
- Fatal signals in offline runs are seen by `crash_guard`, which takes its handlers back after `MPI_Init` because libgfortran (default `-fbacktrace`) installs its own before the Fortran main starts. This is done on the C, Fortran 77 / `use mpi` and `use mpi_f08` (Open MPI `mpi_init_f08_`) init paths.

---

### 3.5 Differential Run for Silent Wrong Results

A run that finishes with a wrong answer at some rank counts only (right at `-np 1`, wrong at `-np 4`) gives the other commands nothing to look at: no rank crashed or hung, and no variable differs between ranks, because the defect is the same on every rank and depends on the decomposition. `diff-run` compares the program with itself:

```bash
mpidbg diff-run -- mpirun -np 4 ./bin/app --case default      # np=1 reference is derived from -np
mpidbg diff-run --ref-np 2 --match neigh,comm -- srun -n 8 ./app
```

It runs the job twice (the reference at `--ref-np`, default 1, and as given), counts the calls and sums the scalar return values of the application's own functions in both, reduced over ranks, and prints the **first function, in the reference run's call order, whose results differ**:

```text
1. `neighbor_sum` (neigh_build.c): 1000 calls in both runs, return values add up to 14236.95 vs 14183.51667 (np=1 vs np=4)
```

How to read it:

- A function reported with the **same call count** and a different return sum computed something different. A function that calls it usually differs too, so the earliest entries are symptoms. The cause is in the first entry or in what it reads (a field set by an earlier function, a table, a ghost layer): read it, then find where its inputs are written. The reported function is usually one call away from the defect, not the defect.
- A function that writes its result through a pointer (`void f(.., double *out)`, or any Fortran scalar argument) is read back after each call, and shows up as `the value written through `out``, with the same meaning as a return sum. At most four such parameters per function; `const` ones, byte buffers and functions that free memory are skipped.
- A **different call count** that is not just once more per extra rank (a loop that ends early, a branch taken on some ranks only) is reported with both counts.
- Functions called once per rank in both runs whose *average* result differs are listed separately and weakly: each rank holds a different part, so that is often legitimate.
- **Shared libraries.** A program that is a thin `main` over `liblammps.so` (LAMMPS, or any code built as a library) has its functions in the library, so the files mapped into the process are traced too, up to six: the executable and every library that is not a system or runtime library (`libc`, `libstdc++`, `libgfortran`, the MPI stack and its transports, CUDA, MKL, ... are skipped by file name, as is anything under `/lib`, `/usr/lib` and the like), has DWARF functions, and is under 1 GiB. The report says which files were traced (`Modules traced (functions each): lmp_mpi (0), liblammps_mpi.so.0 (203)`); a function is named by its source file, not its library. A library of 75 MB with thousands of functions needs `--match` (names or file names): tracing 1,500 functions of `liblammps` takes about 30 s to set up and minutes to read back (the cost grows with the square of the number of functions), against 20 s in all for `--match Neighbor,NPair,NBin`.
- Functions called more than `--call-limit` times (default 2000) stop being traced and are not compared; the report says how many. Raise the limit, or narrow `--match` (names or file names, comma separated), to look at them. `--max-funcs` (default 1500) keeps the largest functions when more match. Use `--rtol <TOL>` (default `1e-8`) for the return-sum relative tolerance and `--max-lines <N>` (default `12`) to cap how many differing functions are printed.

Limits: only out-of-line functions with DWARF in the executable **and the application's own shared libraries** are traced (inlined code is not), scalar returns are read from the registers on x86-64 only (elsewhere calls are counted but values are not compared), a struct returned, a struct field or an array element is not seen, and neither is a function the compiler inlined, and each traced call costs about 150 µs while the function is still counted, so the run takes longer than normal (the report says when a run was cut by `--max-time`). Both runs use the same launcher; give `--ref-cmd "<whole launch line>"` when the rank count cannot be changed with `-np`/`-n`/`--ntasks`.

### 3.6 Races That Fail Some Runs

A message-ordering race can corrupt one run in five and leave nothing to inspect in the other four.

```bash
mpidbg --agent --repeat 20 --jitter 200 -o /tmp/race run --msgq -- mpirun -np 4 ./app
```

- `--repeat N` starts the same unattended command up to N times (logbooks `<output>-run<K>`) and stops at the first run that does not complete: the output is that run's digest under a header with the failure rate seen so far (`run 5 of up to 20 did not complete (fault); the 4 run(s) before it completed, so the failure rate is about 1 in 5`). If every run completes it says so and prints the last digest. Put `-o` before `run`.
- `--jitter US` (also `MPIDBG_JITTER_US=US`) makes the tracker pause for a random time of up to US microseconds at every point-to-point call, collective and completion, which makes orderings that are rare on a quiet machine likely. It needs `run --msgq`.
- **Message matched in the wrong round.** The tracker stamps every point-to-point call with the rank's *epoch*, the number of collectives it had completed (a nonblocking one counts when a test or wait sees it finish). The k-th send from A to B with a tag matches the k-th receive at B from A with that tag, so the two can be paired afterwards. A tag that carries the messages of several epochs and has a message received in an earlier epoch than the one it was sent in is the nonblocking-consensus (NBX) bug where every round uses one tag: the sender's next round overtook the receiver's current one. The digest prints, also for a run that ends with a wrong answer and no fault:

```text
MESSAGE MATCHED IN THE WRONG ROUND: tag 77: rank 1's message #2 (sent at nbx_tag_reuse.c:25 after 1 collective(s)) was received by rank 0 at nbx_tag_reuse.c:34 after only 0: the next round was matched in this one (tag used in epochs 0, 1)
```

  A message sent after a nonblocking barrier finished and received before the receiver noticed is legal split-phase code and is not reported unless the same tag also carries other epochs. Needs `run --msgq`; ranks whose point-to-point history (the last 256 calls) wrapped are skipped.

### 3.7 Where a Faulting Value Came From

A crash is reported where the symptom shows; the defect is often one call earlier. `*column_value(map, g)` segfaults in `assemble_field`; the wrong line is `column_is_owned`. At a fault the digest therefore ends its details with a *value provenance* block, and a session can ask for it at any stopped user frame:

```bash
mpidbg session exec --id dbg "[3] frame user"
mpidbg session exec --id dbg "[3] provenance"        # alias: prov
```

```text
=== Value provenance of assemble.c:11 (assemble_field): calls whose results feed it, evaluated now on [1-3] ===
  column_value(map, g) [column_map.c:26] = NULL on [1-3]
    inside column_value: column_is_owned(map, g) [column_map.c:22] = 0 on [1-3]
  column_value(map, g - 1) [column_map.c:26] = invalid pointer 0x7e1 on [1], non-NULL on [2-3]
    inside column_value: column_is_owned(map, g - 1) [column_map.c:22] = 1 on [1], 0 on [2-3]
  column_value(map, g + 1) [column_map.c:26] = NULL on [1-3]
    inside column_value: column_is_owned(map, g + 1) [column_map.c:22] = 0 on [1-3]
```

Read it as: each line is a call to one of the program's own functions whose result flows into the stopped statement, with `[file:line]` of its definition. "flows into" means the call is on an earlier line and its result reached the statement through that variable; here the receive buffer that an `MPI_ERR_TRUNCATE` message did not fit (TB-05):

```text
=== Value provenance of ghost_layer.c:41 (exchange_ghost_layer): calls whose results feed it, evaluated now on [1] ===
  layer_budget(LAYER_WIDTH) [budget.c:4] flows into `budget` (ghost_layer.c:34) = 9 on [1]
  pack_layer(p, source, out) [ghost_layer.c:16] flows into `nout` (ghost_layer.c:32)
    inside pack_layer: layer_start(p) [ghost_layer.c:11] = 234 on [1]
    inside pack_layer: is_active(p->first + i) [ghost_layer.c:7]
```

The indented lines are the calls inside that callee, evaluated with the caller's actual arguments, so the answer to "why did it return NULL" is in the digest: on rank 1 the ownership test said that column 249, which belongs to rank 0, is owned, and `column_value` read the word before its array as a pointer.

- **How.** A backward slice over the *source text* of the stop frame's function: it starts at the identifiers of the stopped statement and follows assignments, declarations and out-parameters upwards, collecting the program's own function calls (not MPI or libc); each is expanded one level. Comments, strings and preprocessor lines are ignored, simple `#define NAME value` macros are substituted.
- **Values.** Each expression is evaluated in the stopped process on the faulting ranks. A function gdb cannot call (a `static` that was inlined) is replaced by its single `return` expression with the actual arguments substituted. A function that is not provably free of side effects (it writes through a pointer or a global, calls MPI, I/O or `malloc`, or recurses) is listed without a value and never called. Pointers print as `NULL`, `non-NULL`, or `invalid pointer 0x7e1` (below 64 KiB nothing is ever mapped: a header word or an index read as an address).
- **Limits.** The analysis is lexical and over-approximates: at most 6 direct calls and 8 callee calls are shown; control dependence (a call in an `if` condition) is not followed; C and C++ free functions at file scope only; the source must be readable next to the stop file (same directory, `../include`, `../src`, `..`). The values are those of the stop, not of the moment a variable was assigned (no `rr` replay in this version). When no call feeds the statement the session command says so and the digest stays silent.

### 3.8 Errors a Library Unwinds Before the Job Fails

PETSc reports an error by calling `PetscError` where it is detected and again in every caller up to `main`, and only then aborts; LAMMPS's `Error::all` finalises MPI and calls `exit(1)`. When the job finally fails, the frame that found the problem is gone: the stack is `main -> PetscError`, or there is no stack at all. For such programs `--agent` arms a breakpoint on the raise functions, captures the first raise (the other ranks are paused so that nothing moves), resumes the job, and uses the capture only if the job then fails:

```text
- **Outcome:** `fault` — first error raised in DMPlexGetCellType (plex.c:5683) on rank(s) [0-1]; then SIGABRT on rank(s) [0] in main (ex105.c:95)
- **Primary Location:** `DMPlexGetCellType (plex.c:5683)`
=== First error raised on rank(s) [0-1] in DMPlexGetCellType (plex.c:5683), via PetscError ===
  stack at the raise:
  [#0] main (ex105.c:95) — 2 rank(s) [0-1]
    └─► [#1] DMPlexDistributeOverlap (plexdistribute.c:2149) — 2 rank(s) [0-1]
        └─► [#2] DMPlexDistributeOverlap_Internal (plexdistribute.c:2066) — 2 rank(s) [0-1]
            └─► [#3] DMPlexStratifyMigrationSF (plexdistribute.c:914) — 2 rank(s) [0-1]
                                └─► [#8] DMPlexGetCellType (plex.c:5683) — 2 rank(s) [0-1]
                                    └─► [#9] PetscError (err.c:384) — 2 rank(s) [0-1] ● (2 stopped)
  locals of DMPlexGetCellType (plex.c:5683):
[0-1]: cell = 14
...
=== The job then failed: SIGABRT on rank(s) [0] in main (ex105.c:95) ===
```

For LAMMPS the same block carries the error text: `str = "Unknown command: this_is_not_a_command 1 2"` in `Input::file`, where the digest used to say only "exited abnormally at error.cpp:177".

- **What is armed.** `PetscError`, `LAMMPS_NS::Error::one` and `LAMMPS_NS::Error::all`, each only if the program's executable (an ELF file on the launch line) mentions it: PETSc user code calls `PetscError` through `PetscCall` and `SETERRQ`, and LAMMPS links its `Error` class into `lmp`. Nothing is armed for any other program, because a breakpoint needs a gdb on every rank, which an unattended run otherwise avoids until a rank fails; for the same reason the automatic arming stops at 64 ranks. `--raise-break FUNC` (or `FUNC if COND`, repeatable) arms a function whatever the program or job size (use it for petsc4py, where the executable is Python); `--no-raise-break` turns it all off. `MPI_Abort` is already held by the crash guard, so its callers need nothing here. The raise functions are classified as plumbing, so `frame user` selects their caller everywhere (`stree`, the digest's primary location, `provenance`).
- **When it is used.** Only the first raise is captured (then the breakpoints are removed) and only if the job fails afterwards: a fault, a non-zero exit, or a hang. An error the program raises and handles is not reported when the job completes. If it handles one error and later fails for another reason, the digest still shows the first raise, so read the line after the block (`The job then failed`).
- **In a session.** `raise` arms the same breakpoints (`raise <func> [if <cond>]` adds one, `raise off` removes them): the rank that raises stops there, the others are paused, and `frame user`, `locals` and `up` work on the frame that found the problem.
- **Also changed.** A local that gdb could not read (`<error reading variable: ...>`) is no longer printed as a value in the digest.
- **Cost.** About 0.6 s to arm the breakpoints on a 23 MB C++ binary and a gdb per rank; nothing while the job runs.

## 4. Worked Examples on Real-World Bug Classes

### Playbook A: Partition-Divergent Collective Hang (`tb06_palace_loss_hang`)
**Scenario:** Ranks `0..2` have `0` lossy boundary elements and enter `MPI_Allreduce`, while Rank `3` owns the lossy port boundary (`local_boundary_elems = 12`, `has_imag = 1`) and enters a non-collective damping loop instead.

**Single Agent Command:**
```bash
mpidbg --agent --hang-timeout 3 -o /tmp/tb06 run --msgq -- mpirun -np 4 ./tb06_palace_loss_hang
```

**What `mpidbg` Returns (in one call):**
```text
=== Call-Stack Divergence in `assemble_curl_curl_system` (tb06_palace_loss_hang.c) — 4 ranks [0-3] ===
  ├─► [0-2] (3 rank(s)) at line 29: `MPI_Allreduce` -> leaf MPI_Allreduce
  ├─► [3] (1 rank(s)) at line 25: `compute_boundary_damping` -> leaf __nanosleep
  Divergent Variables in `assemble_curl_curl_system`:
    [0-2]: local_boundary_elems = 0
    [3]: local_boundary_elems = 12
    [0-2]: port_loss_tangent = 0
    [3]: port_loss_tangent = 0.025000000000000001
    [0-2]: has_imag = 0
    [3]: has_imag = 1
  Uniform Variables in `assemble_curl_curl_system`: comm = 0x601860 <ompi_mpi_comm_world>, nprocs = 4, freq_ghz = 5
  --- tb06_palace_loss_hang.c (lines 20..30) ---
      24 |     if (has_imag) {
  ►   25 |         compute_boundary_damping(local_boundary_elems, port_loss_tangent);  // <-- [3] -> compute_boundary_damping
      26 |     } else {
      27 |         double local_energy = freq_ghz * (double)(rank + 1);
      28 |         double total_energy = 0.0;
  ►   29 |         MPI_Allreduce(&local_energy, &total_energy, 1, MPI_DOUBLE, MPI_SUM, comm);  // <-- [0-2] -> MPI_Allreduce
      30 |     }
INCOMPLETE COLLECTIVE: MPI_Allreduce on MPI_COMM_WORLD (seq #1): waiting ranks [0-2] (3/4); missing ranks [3]
```
The agent sees the exact file, line numbers (`25` vs `29`), the variable causing the branch (`has_imag`), and the missing collective participant (`[3]`) without adding a single `printf`.

---

### Playbook B: Empty-Subdomain Collective Datatype & Root Mismatch (`tb07_underworld_dtype_mismatch`)
**Scenario:** Rank `3` has `0` particles after advection and falls back to an `int32` (`4B`) dummy array with `count=1, root=0`, while Ranks `0..2` pass `float64` (`8B`) with `count=64, root=3`.

**Agent Commands:**
```bash
mpidbg --agent --hang-timeout 3 -o /tmp/tb07 run --msgq -- mpirun -np 4 ./tb07_underworld_dtype_mismatch
```

**What `mpidbg` Returns:**
```text
COLLECTIVE PARAMETER MISMATCH: MPI_Bcast on MPI_COMM_WORLD: root mismatch ([3]: root=0 vs [0-2]: root=3)
COLLECTIVE PARAMETER MISMATCH: MPI_Bcast on MPI_COMM_WORLD: datatype size mismatch ([3]: datatype_size=4B vs [0-2]: datatype_size=8B)
COLLECTIVE PARAMETER MISMATCH: MPI_Bcast on MPI_COMM_WORLD: count mismatch ([3]: count=1 vs [0-2]: count=64)
DEADLOCK: 4 ranks can never proceed: [0-3]
```

---

### Playbook C: Pre-Abort `MPI_ERR_TRUNCATE` Trap (`tb05_lammps_err_truncate`)
**Scenario:** Rank `1` sends `16` border atoms (`64B`) to Rank `2`, which posted `MPI_Recv` with `max_recv_atoms = 4` (`16B`). Normally Open MPI prints an abort banner and destroys the stack before GDB can inspect `max_recv_atoms`.

**Agent Commands:**
```bash
mpidbg --agent -o /tmp/tb05 run --msgq -- mpirun -np 4 ./tb05_lammps_err_truncate
```

**What `mpidbg` Returns:**
- `msgq_tracker.c` intercepts `MPI_ERR_TRUNCATE` synchronously inside `mqt_errhandler_fn` on Rank `2` and raises `SIGABRT` while `exchange_triclinic_borders` is still on the stack.
- `mpidbg` auto-selects `#8 exchange_triclinic_borders (tb05_lammps_err_truncate.c:18)` and prints:
```text
[2]: MPI_ERROR: MPI_ERR_TRUNCATE: message truncated in MPI_Recv
[2]: rank = 2
[2]: triclinic_tilt_atoms = 16
[2]: max_recv_atoms = 4
```

---

### Playbook D: Single-Rank Out-of-Bounds Segfault (`tb02_mfem_hypre_col_oob`)
**Scenario:** Rank `2` confuses a global column index (`col_map_offd[0] = 40`) with a local column index (`local_num_cols = 16`) and segfaults while Ranks `0, 1, 3` wait in `MPI_Barrier`.

**Agent Commands:**
```bash
mpidbg --agent -o /tmp/tb02 run -- mpirun -np 4 ./tb02_mfem_hypre_col_oob
```

**What `mpidbg` Returns:**
```text
- **Outcome:** `fault` — SIGSEGV on rank(s) [2] in hypre_par_matrix_threshold (tb02_mfem_hypre_col_oob.c:15)
[2]: rank = 2
[2]: local_num_cols = 16
[2]: col_start = 32
[2]: global_offd_col = 40
[2]: faulty_idx = -1094967296
```

---

## 5. Drop-In Prompt / Skill Snippet for Coding Agents

Copy the block below into your agent's `CLAUDE.md`, `.cursorrules`, or `SKILL.md` when working on an MPI repository:

```markdown
## Debugging MPI Hangs, Crashes, and Numerical Bugs with `mpidbg`

Do NOT add per-rank `printf` statements or guess which rank failed. Use `mpidbg`:

1. **One-shot triage (run first on any crash, `MPI_Abort`, or hang):**
   ```bash
   mpidbg --agent --hang-timeout 10 -o /tmp/triage run --msgq -- mpirun -np 4 ./your_binary [args...]
   ```
   This prints a compact (< 1,500 token) Markdown digest containing:
   - Exact faulting rank(s), signal / `MPI_ERR_*`, and user-frame local variables (`locals`).
   - `Value provenance`: the program's own calls whose results feed the faulting statement, with per-rank return values (the defect is often one call before the symptom). Also `mpidbg session exec --id dbg "[3] provenance"`.
   - `First error raised`: the frame, stack and locals where a library (PETSc, LAMMPS) first detected an error it then unwinds before aborting; `--raise-break FUNC` adds a function, `--no-raise-break` turns it off.
   - Automated call-stack and local-variable divergence across ranks (`why-diverged`).
   - Wait-for cycle, `INCOMPLETE COLLECTIVE`, `COLLECTIVE CALL-SITE MISMATCH`, and `COLLECTIVE PARAMETER MISMATCH` (`deadlock`).
   - Merged `ParallelStackTree` across all ranks.

2. **Interactive multi-turn debugging (for stepping, breakpoints, or numerical bugs):**
   ```bash
   mpidbg session start --id dbg --msgq -- mpirun -np 4 ./your_binary [args...]
   mpidbg session exec --id dbg "break solver.c:120; continue"
   mpidbg session exec --id dbg "why-diverged"
   mpidbg session exec --id dbg "diff-ranks [0-2] [3]"
   mpidbg session exec --id dbg "outliers residual"
   mpidbg session exec --id dbg "[3] frame user; [3] locals; [3] up; [3] locals"
   mpidbg session stop --id dbg
   ```
   Always run `mpidbg session stop --id dbg` when done so no cluster processes remain allocated.
```

---

## 6. Related Documentation
- [`skills/mpidbg/SKILL.md`](../skills/mpidbg/SKILL.md) — Drop-in skill file for Claude Code, Antigravity, Cursor, and Codex.
- [`docs/USER_GUIDE.md`](USER_GUIDE.md) — Full CLI and TUI command reference.
- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — System architecture, overlay tree, and GDB/MI2 driver design.
- [`SECURITY.md`](../SECURITY.md) — Multi-tenant cluster threat model and MCP trust boundary.
