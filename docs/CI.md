# Continuous integration

GitHub Actions workflows in `.github/workflows/`. Everything that can run on a hosted runner does; the
rest (GPUs, real multi-node Slurm, and Cray MPICH) is covered by cluster testing.

| Workflow | When | What it checks | Gate? |
|---|---|---|---|
| `ci.yml` / Lint | push, PR | `cargo fmt --check`, `cargo clippy --locked -D warnings` (pinned toolchain), `aarch64` cross-check (`-D warnings`), Python and shell script syntax, and third-party crate SPDX license allow-list check (`packaging/generate_third_party_notices.py --check`) | yes |
| `ci.yml` / Build and unit tests | push, PR | `cargo build --workspace --all-targets`, `cargo test --workspace --lib --bins` on Ubuntu 22.04, 24.04, and `ubuntu-24.04-arm`; verifies the debugger binaries link **no** forbidden host libraries (ncurses, ssl, zmq, libdw, libelf, libunwind, bfd, PMIx) | yes |
| `mpi.yml` / scenarios | push, PR, nightly | the full `tests/scenarios/` suite (crash, assert, divide by zero, stack overflow, early exit, hang, deadlock, mismatched collective, tag mismatch, NaN) against **Open MPI** on Ubuntu 22.04, 24.04, and `ubuntu-24.04-arm` and **MPICH** (22.04) | yes |
| `mpi.yml` / end-to-end | push, PR, nightly | 27 core non-interactive E2E scripts (CLI session, message queues + TUI, Fortran PMPI, `diff-run`, provenance, raise, MCP, memory/heap checks, phase 8 & 9 hardening, read-only install, running stack, C++ unwind, DDT ergonomics, core-file triage `e2e_core_files.sh`, PBS attach simulation), launch-mode rerun under **Yama `ptrace_scope=1`** (`PR_SET_PTRACER` narrowing), and TUI PTY tests (`e2e_tui_keys.sh`, `e2e_tui_session.sh`) | yes |
| `mpi.yml` / end-to-end (aarch64) | push, PR, nightly | 28 core CPU E2E scripts (including `e2e_crash_triage`, `e2e_running_stack` exercising native `aarch64` `.eh_frame` CFI unwinding, `e2e_ddt_ergonomics`, and `e2e_core_files.sh`), launch-mode rerun under **Yama `ptrace_scope=1`**, and TUI PTY tests on native `ubuntu-24.04-arm` with Open MPI | yes |
| `mpi.yml` / end-to-end (extended) | push, PR, nightly | 10 additional CPU E2E scripts covering action points, watchpoints, sparklines + TUI (`e2e_sparklines_tui.py`), `compare`, OpenMP hybrid threads, orphan cleanup, `start-at`, Fortran suite, GDB DWARF-5 selection, and heap tracking + TUI (`e2e_heap_tui.py`) | yes |
| `mpi.yml` / Python+MPI | push, PR, nightly | `tests/e2e_python_mpi.sh` live matrix across CPython **3.12**, **3.13**, **3.14**, and free-threaded **3.14t** on `x86_64`, plus **3.13**, **3.14**, and **3.14t** on native `ubuntu-24.04-arm` | yes |
| `mpi.yml` / Tier-A | push, PR, nightly | the curated Tier-A corpus (`tests/tier_a_mbb/curated`) through `mpidbg --offline` against **Open MPI** on Ubuntu 22.04 and 24.04 (`tests/e2e_tier_a_mbb.sh`): false positives, misses, harness errors or under 90% line localisation fail the job. The scorecard is uploaded as the `tier-a-scorecard-<os>` artifact | yes |
| `slurm.yml` | push, PR, nightly | a real one-node Slurm (munge, slurmctld, slurmd) started by `.github/scripts/setup-slurm.sh`; scenarios inside an allocation; `e2e_cli_session.sh` with its `srun` suite; `mpidbg run -- srun ...` | yes (Ubuntu 22.04 & 24.04) |
| `ompi5.yml` | nightly, manual | Open MPI 5.0 built from source (cached): scenario suite and message-queue deadlock analysis through Open MPI's own `mqs` plugin | no (not on push) |
| `pbs.yml` | nightly, manual | a real single-node OpenPBS server built from source (cached): `qsub` jobs, `mpidbg` inside a PBS batch job, and `mpidbg attach --pbs-job` to a running PBS job | no (not on push) |
| `release.yml` | `v*` tag, manual | release tarball, Python wheel, Tcl modulefile, and `THIRD_PARTY_NOTICES` for `x86_64` and (experimentally) `aarch64`, built with `--locked` in `manylinux_2_28`; checks forbidden libraries, glibc <= 2.28, wheel install, and tarball unpack/layout. A `v*` tag publishes a GitHub Release, and stable `v*` tags (no hyphen) also publish the wheels to PyPI via Trusted Publishing (`pypi` environment) | no (not on push) |
| `gpu.yml` | manual | GPU scenarios and device-focus e2e (CUDA or HIP) | needs a self-hosted runner labelled `gpu` |

"Gate" means a failure turns the workflow red. Experimental legs use `continue-on-error`: they run and show up in the checks
list but do not fail the workflow. To make these checks *required* for merging, add them under branch protection rules.

## Notes on specific checks

- **`Cargo.lock` is committed.** The lint job and every package build use `--locked`, so a change to the dependencies in
  `Cargo.toml` needs the lock file in the same commit (`cargo update -p <crate>`, or any `cargo build`).
  `rust-version` in `Cargo.toml` is the oldest toolchain the workspace was built and unit-tested with; CI does not
  re-check it.
- **Lint toolchain:** `rustfmt` and `clippy -D warnings` run on a pinned toolchain (see `ci.yml`) so that a new Rust
  release cannot turn the build red on its own. Bump the pin deliberately in both `ci.yml` and `release.yml`.
  The one-off formatting commit is listed in `.git-blame-ignore-revs`.
- **MPICH (Hydra):** runs on Ubuntu 22.04 (MPICH 4.0). Ubuntu 24.04's MPICH 4.2 cannot be used: it is built for PMIx but
  its `mpiexec` speaks PMI-1, so even a plain `mpiexec -n 3` starts three one-rank jobs (a sanity step checks this), and
  its default UCX transport aborts in `MPI_Init` on hosted runners (the job sets `UCX_TLS=tcp,self,sm`). Some scenario
  lines are launcher-specific: `expect@ompi:` / `expect@hydra:` / `expect@slurm:` in the `.scn` files.
- **Open MPI 4.1 on hosted runners vs. Open MPI 5.0:** hosted runners install Ubuntu's Open MPI 4.1.x (22.04: 4.1.2, 24.04: 4.1.6), while `ompi5.yml` covers Open MPI 5.0. They differ in ways that matter to the shims (for example `MPI_Type_get_name` pads the name to `MPI_MAX_OBJECT_NAME` bytes in 4.x).
- **Timing:** scenario sessions use waits of several seconds on shared two-core runners. If a job turns flaky, raise the
  scenario's `max-seconds` or the wait, rather than re-running until green.

## Running the same steps locally

```bash
cargo build --workspace --all-targets && cargo test --workspace --lib --bins
python3 packaging/generate_third_party_notices.py --check
MPIDBG_LAUNCHER="mpiexec -n" ./tests/run_scenarios.sh -v     # MPICH or another Hydra-based MPI
./tests/run_scenarios.sh -v                                  # Open MPI (flags added automatically)
```

`tests/run_scenarios.sh` picks the launcher itself: Open MPI's `mpirun` with `--oversubscribe`, otherwise `mpiexec`,
otherwise `srun` (Cray). Set `MPIDBG_LAUNCHER` to override.

## Not covered here (and why)

- **GPUs:** hosted runners have none. Use `gpu.yml` with a self-hosted runner, or test on a GPU node.
- **Cray MPICH:** verified on HPE Cray EX systems. Open MPI 5 is covered by the nightly `ompi5.yml`.
- **Multi-node Slurm:** needs containers or several machines. The tree/overlay logic is covered by the
  `tree_multinode` unit-level test; real multi-node runs are cluster tests.
- **aarch64 multi-node / GPU / Slurm:** native `ubuntu-24.04-arm` CI runs the unit tests, Open MPI scenario suite, and
  core CPU E2E suite (single node, 4 KB pages). ARM clusters (e.g. Grace-Hopper, 64 KB pages, Slurm, GPU) are not covered
  in hosted CI.
