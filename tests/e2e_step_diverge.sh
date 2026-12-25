#!/usr/bin/env bash
# Regression: after ranks diverge (rank 0 inside `if`, others waiting in MPI_Finalize) a `next` on
# all ranks must return after a short grace listing the still-running ranks (not wait 60 s), and
# the stopped rank must keep stepping.
#   ./tests/e2e_step_diverge.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
if command -v mpirun >/dev/null 2>&1; then
    L="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    L="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-diverge-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() { grep -Fq -- "$1" "${W}/out" || { echo "FAIL: missing: $1"; cat "${W}/out"; exit 1; }; }
LINE_IF=$(grep -n '^    if (rank == 0)' tests/mpi_fixtures/step_diverge.c | cut -d: -f1)
cat > "${W}/s.dbg" <<EOT
set wait-timeout 60
run ${L} ./tests/mpi_fixtures/bin/step_diverge
break step_diverge.c:${LINE_IF}
continue
next
next
next
next
ranks
kill
quit
EOT
start=$(date +%s)
timeout 120 ./target/debug/mpidbg --batch -x "${W}/s.dbg" > "${W}/out" 2>&1 || { cat "${W}/out"; exit 1; }
elapsed=$(( $(date +%s) - start ))
# The diverging `next` returns with ranks 1-3 reported as still running.
need "[1-3] still running"
# ...promptly: the three diverging steps would otherwise cost 60 s each.
[ "${elapsed}" -lt 40 ] || { echo "FAIL: stepping took ${elapsed}s (blocked on ranks waiting in MPI?)"; cat "${W}/out"; exit 1; }
# Rank 0 alone keeps stepping afterwards.
grep -Eq '^\[0\]: stopped in main \(step_diverge.c:17\)' "${W}/out" || { echo "FAIL: rank 0 did not keep stepping"; cat "${W}/out"; exit 1; }
if grep -Eq "Timed out" "${W}/out"; then echo "FAIL: a step timed out"; cat "${W}/out"; exit 1; fi
# Everyone reaches MPI_Finalize; stepping over it must complete (it used to hang the main thread
# while GDB kept the runtime threads stopped).
grep -Eq '^\[0\]: stopped in main \(step_diverge.c:18\)' "${W}/out" || { echo "FAIL: next over MPI_Finalize did not complete"; cat "${W}/out"; exit 1; }
echo "  ok: divergent next returned early (${elapsed}s total), rank 0 kept stepping"
echo "ALL OK"
