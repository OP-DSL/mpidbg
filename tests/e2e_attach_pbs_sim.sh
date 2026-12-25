#!/usr/bin/env bash
# `mpidbg attach --pbs-job` without a PBS server: a hanging MPI job runs with PBS_JOBID set (as the PBS MOM
# would set it), and a fake `qstat -f` reports this node as the job's exec_host. Exercises node lookup, the node
# daemon's rank discovery by $PBS_JOBID, freezing, the stack tree, and detaching. The real-PBS path (pbsdsh/ssh to
# other nodes, qstat against a live server) is covered only by the OpenPBS workflow, if enabled.
#   ./tests/e2e_attach_pbs_sim.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-pbs-sim.XXXXXX")"
JOB_PID=""
cleanup() {
    if [ -n "${JOB_PID}" ]; then kill "${JOB_PID}" 2>/dev/null || true; wait "${JOB_PID}" 2>/dev/null || true; sleep 1; fi
    [ "${KEEP:-0}" = 1 ] || rm -rf "${W}" || true
}
trap cleanup EXIT

# Fake PBS client: `qstat -f <job>` as OpenPBS prints it, with a wrapped exec_host line.
mkdir -p "${W}/bin"
HOST="$(hostname -s)"
cat > "${W}/bin/qstat" <<QS
#!/usr/bin/env bash
[ "\$1" = "-f" ] || exit 2
case "\$2" in
  4242*) printf 'Job Id: 4242.sim-server\n    Job_Name = sim\n    job_state = R\n    exec_host = ${HOST}/0*4+\n\t${HOST}/1*4\n    Resource_List.nodect = 1\n' ;;
  *) echo "qstat: Unknown Job Id \$2" >&2; exit 153 ;;
esac
QS
chmod +x "${W}/bin/qstat"

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "open mpi|open-rte"; then
    LAUNCH4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
elif command -v mpiexec >/dev/null 2>&1; then
    LAUNCH4="mpiexec -n 4"
else
    LAUNCH4="srun --overlap --overcommit --cpu-bind=none -N 1 -n 4"
fi

echo "=== start a 4-rank job that hangs (PBS_JOBID=4242.sim-server)"
# The job id appears in the rank processes' environment, as in a real PBS job.
PBS_JOBID=4242.sim-server ${LAUNCH4} ./tests/mpi_fixtures/bin/deadlock_p2p --pair --timeout 90 \
    > "${W}/job.out" 2>&1 &
JOB_PID=$!
sleep 4

cat > "${W}/attach.dbg" <<'DBG'
ranks
stree
detach
quit
DBG

echo "=== attach by PBS job id (long form, qstat finds the node)"
PATH="${W}/bin:${PATH}" timeout 120 ./target/debug/mpidbg --batch -x "${W}/attach.dbg" attach --pbs-job 4242.sim-server \
    > "${W}/attach.out" 2>&1 || { cat "${W}/attach.out"; echo "FAIL: attach"; exit 1; }
cat "${W}/attach.out"
grep -Fq "World: 4" "${W}/attach.out" || { echo "FAIL: expected 4 ranks"; exit 1; }
grep -Eq "Stopped: \[0-3\]" "${W}/attach.out" || { echo "FAIL: ranks not frozen"; exit 1; }
grep -Fq "PMPI_Recv" "${W}/attach.out" || grep -Fq "MPI_Recv" "${W}/attach.out" || grep -Fq "deadlock_recv_pair" "${W}/attach.out" \
    || { echo "FAIL: stack tree does not show the waiting ranks"; exit 1; }

echo "=== attach by the numeric part only, via the REPL command"
printf 'attach --pbs-job 4242\nranks\ndetach\nquit\n' > "${W}/attach2.dbg"
PATH="${W}/bin:${PATH}" timeout 120 ./target/debug/mpidbg --batch -x "${W}/attach2.dbg" > "${W}/attach2.out" 2>&1 \
    || { cat "${W}/attach2.out"; echo "FAIL: REPL attach"; exit 1; }
grep -Fq "Attached to PBS job 4242" "${W}/attach2.out" || { cat "${W}/attach2.out"; echo "FAIL: banner"; exit 1; }

echo "=== an unknown job id fails cleanly"
if PATH="${W}/bin:${PATH}" timeout 60 ./target/debug/mpidbg --batch -x "${W}/attach.dbg" attach --pbs-job 999.nope > "${W}/bad.out" 2>&1; then
    echo "FAIL: attach to an unknown job succeeded"; exit 1
fi
grep -Eq "Unknown Job Id|no exec_host|failed" "${W}/bad.out" || { cat "${W}/bad.out"; echo "FAIL: unclear error"; exit 1; }

echo "=== E2E PBS attach (simulated scheduler) PASSED ==="
