#!/usr/bin/env bash
# End-to-end verification for WI-009 (DDT-inspired split-pane TUI) on a real pty + 16-rank mpirun.
#   ./tests/e2e_tui_session.sh
set -euo pipefail

if [ "${SLURM_PROCID:-0}" != "0" ]; then
    exit 0
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins

# 16-rank single-node launcher: Open MPI `mpirun` when installed (cl), otherwise a Slurm step
# (HPE Cray EX / cray-mpich sites such as komondor, which ship no `mpirun`).
if [ -n "${MPIDBG_E2E_LAUNCH16:-}" ]; then
    LAUNCH16="${MPIDBG_E2E_LAUNCH16}"
elif command -v mpirun >/dev/null 2>&1; then
    LAUNCH16="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 16"
else
    LAUNCH16="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 16"
fi
export LAUNCH16

TMP_WORK="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-tui-e2e.XXXXXX")"
trap 'rm -rf "${TMP_WORK}"' EXIT

cat > "${TMP_WORK}/cli_iter_test.c" <<'CEOF'
#include <mpi.h>

static int advance_iter(int iter) {
    int next_val = iter * 10;
    return next_val;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int iter = (rank == 7) ? 9 : 10;
    int updated = advance_iter(iter); /* line 13: breakpoint target */
    int sum = 0;
    MPI_Allreduce(&updated, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Finalize();
    return (sum > 0) ? 0 : 1;
}
CEOF
MPICC_BIN="mpicc"; [ -n "${CRAYPE_VERSION:-}" ] && MPICC_BIN="cc"
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer "${TMP_WORK}/cli_iter_test.c" -o "${TMP_WORK}/cli_iter_test"

python3 -u tests/e2e_tui_driver.py ./target/debug/mpidbg "${TMP_WORK}/cli_iter_test"
