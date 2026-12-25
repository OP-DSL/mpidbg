# PBS (OpenPBS, PBS Professional, Torque)

`mpidbg` is scheduler-neutral where it matters, so a PBS system needs little. This page says what works, what was
tested, and what has not been.

## Launching under PBS: works like anywhere else

`mpidbg run -- <launcher> ...` needs only the launcher that starts your MPI ranks (`mpirun`, `mpiexec`). The rank
shims and the per-node daemons find each other over TCP, with no help from the scheduler. In an interactive job
(`qsub -I`) or a batch script:

```bash
qsub -I -l select=2:ncpus=8:mpiprocs=8
mpidbg run -- mpirun -np 16 ./app          # Open MPI built with TM support, or MPICH/Hydra, reads $PBS_NODEFILE itself
```

```bash
#PBS -l select=2:ncpus=8:mpiprocs=8
#PBS -l walltime=00:20:00
mpidbg --offline -o report --hang-timeout 30 run -- mpirun -np 16 ./app     # no terminal: triage report in a batch job
```

Nothing here is PBS-specific in `mpidbg`; it relies on your MPI's PBS integration to place the ranks.

## Attaching to a running PBS job

```bash
mpidbg attach --pbs-job 1234.pbs-server        # the full id, or just 1234
```

or in the REPL: `attach --pbs-job 1234`.

1. The job's nodes come from `$PBS_NODEFILE` (when run inside that job) or from `qstat -f <job>` (`exec_host`).
2. A node daemon is started on every node: directly on the node you are on, through `pbsdsh -h <node>` when run inside a
   PBS job, otherwise through `ssh <node>` (`BatchMode`, so key-based login between nodes must work).
3. Each daemon adopts the processes of this user whose environment has `PBS_JOBID=<id>` and an MPI rank variable
   (`PMIX_RANK`, `OMPI_COMM_WORLD_RANK`, `PMI_RANK`), freezes them, and reports to the coordinator.

`qstat` must be on `PATH` (or use it inside the job). Array jobs: pass the element (`1234[5]`).

## What has been tested

| Piece | How |
|---|---|
| `exec_host` / `qstat -f` / `$PBS_NODEFILE` parsing (PBS Pro, OpenPBS and Torque forms, wrapped lines) | unit tests (`crates/mpidbg-coord/src/scheduler.rs`) |
| Attach: node lookup, rank discovery by `$PBS_JOBID`, freeze, stack tree, detach, unknown job error | `tests/e2e_attach_pbs_sim.sh`: a real hanging MPI job with `PBS_JOBID` set and a stand-in `qstat`; runs on every push |
| A real **OpenPBS 23.06.06** server (single node, built from source): `qsub` batch job running `mpidbg run -- mpirun`; `mpidbg attach --pbs-job <id>` to a running job (real `qstat -f`, real `$PBS_JOBID` such as `2.hostname`) | `.github/workflows/pbs.yml` (nightly and on demand) |
| Multi-node jobs: `pbsdsh -h <node>` / `ssh <node>` starting the remote node daemons | **not verified**: the CI server has one node |
| PBS Professional and Torque (`qstat -f` formatting differences, TM details) | **not verified**: only OpenPBS has been run |

So `attach --pbs-job` is known to work on a single-node OpenPBS server. Treat multi-node attach and the other PBS flavours
as **experimental**. If you try them, please report what `qstat -f` prints for `exec_host` and whether `pbsdsh` or `ssh`
was used.

## Known gaps and ideas

- `--offline` reports and the job banner do not yet record the PBS job id (Slurm's job info is recorded).
- Slurm-specific environment variables are consulted first for rank discovery in `run`; PBS ranks are found through the
  MPI library's variables, which every supported MPI sets.
- A two-node OpenPBS setup in CI (two containers or hosts) would cover `pbsdsh`/`ssh` to other nodes.
