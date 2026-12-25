# Debugging scenarios

Small MPI programs with one known bug each, a scripted debugging session, and the behaviour mpidbg
must show. Run them all (or by name) with:

```bash
./tests/run_scenarios.sh [-v] [name ...]
```

Each scenario is `name.c` + `name.scn`. A `.scn` has `ranks:`, `flags:`, `cmd:` lines (a leading `-`
tolerates an error, e.g. `cmd: -continue` when a hang is expected), and `expect:`, `expect-re:`,
`refuse:` assertions on the session output; `max-seconds:` bounds the run; `arch: x86_64` skips it elsewhere. The comments at the top of
each `.scn` state the expected behaviour in words.

| Scenario | Bug | Expected behaviour |
|---|---|---|
| `segv_null` | rank 2 writes through NULL | SIGSEGV on [2] only, survivors paused, focus `$faulting`, stack names `corrupt` + line |
| `abort_assert` | rank 1 fails `assert` | SIGABRT on [1]; stack shows `check_invariant` above `__assert_fail` |
| `fpe_divzero` | rank 3 integer divide by zero | SIGFPE on [3] at the dividing line (x86_64 only: ARM does not trap) |
| `stack_overflow` | rank 0 unbounded recursion | SIGSEGV in `recurse`, deep stack shown without hanging |
| `exit_early` | rank 2 `_exit(3)` | exit status 3 shown for [2]; others show the launcher's SIGTERM |
| `hang_busy_loop` | rank 1 spins, others in barrier | `continue` reports still running; `interrupt`; stack splits spinner / barrier; **no** deadlock |
| `recv_ring_deadlock` | all ranks `Recv` before `Send` | 4-rank wait-for cycle with each receive named |
| `missing_collective` | rank 3 skips `Allreduce` | `COLLECTIVE MISMATCH: [0-2] in MPI_Allreduce, [3] in MPI_Barrier` + deadlock |
| `unmatched_tag` | `Send` tag 7 vs `Recv` tag 9 | deadlock with "tag mismatch?" hint; queues show the unexpected tag-7 message |
| `nan_divergence` | rank 5 computes NaN | `outliers` isolates [5] and focuses it |
| `gpu_illegal_address` | rank 1's kernel writes through a NULL device pointer | `CUDA_EXCEPTION_14` attributed to [1] only, CUDA focus (device/block/thread) inside `scale_kernel` |
| `gpu_kernel_hang` | rank 2's kernel spins forever, others in barrier | `interrupt` stops all; [2] shows its CUDA focus and `spin_kernel` (not just `cudaDeviceSynchronize`); **no** deadlock |
| `gpu_result_divergence` | rank 1 launches one block too few | `outliers` isolates [1] even in a 4-rank job (median/MAD rule) |
| `gpu_missing_collective` | rank 3 skips `Allreduce` after GPU work | same collective-mismatch + deadlock diagnosis with CUDA-linked ranks |

Writing a new scenario: add `x.c` and `x.scn`, run `./tests/run_scenarios.sh -v x`, read the output,
and write the `expect:` lines from what the debugger *should* say (fix the debugger if it does not).

### GPU scenarios

`gpu_*.cu` scenarios (`gpu: cuda` in the `.scn`) are one source for both vendors (`gpu_compat.h` maps the
`cuda*` calls to `hip*` under hipcc). The runner picks the toolchain it finds: `nvcc` + NVIDIA GPU, or
`hipcc`/`CC -x hip` + `rocgdb` + AMD GPU; on a CPU-only node it prints `SKIP`. Vendor-specific assertions use
`expect@cuda:` / `expect@hip:` (also `expect-re@...`, `cmd@...`); launcher-specific ones `expect@ompi:` (Open MPI), `expect@hydra:` (MPICH / Intel MPI), `expect@slurm:` (srun). One GPU is enough; ranks share it.

```bash
# NVIDIA CUDA GPU node:
./tests/run_scenarios.sh gpu_illegal_address gpu_kernel_hang gpu_result_divergence gpu_missing_collective
# AMD ROCm GPU node (allocate one task per rank):
./tests/run_scenarios.sh gpu_illegal_address gpu_kernel_hang gpu_result_divergence gpu_missing_collective
```

Vendor differences worth knowing: a NULL device write is `CUDA_EXCEPTION_14` on NVIDIA but `SIGSEGV` on AMD (a wild
address is `SIGBUS`); Cray MPICH aborts rank 0 (exit 255) on a mismatched collective instead of hanging, so
`gpu_missing_collective` only requires the mismatch to be named on HIP. If a node lacks the gcc that the Open MPI
wrappers were configured with (e.g. `neumann`), the runner builds with `OMPI_CXX=g++` and the PMPI tracker build
falls back to `OMPI_CC=cc`.
