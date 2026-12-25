#!/usr/bin/env bash
# End-to-end verification script for WI-008 (`mpidbg --cli` / `--batch -x` Parallel CLI & Script Engine).
set -euo pipefail

if [ "${SLURM_PROCID:-0}" != "0" ]; then
    exit 0
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu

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
TEST_PARTITION="${MPIDBG_TEST_PARTITION:-cpu}"

TMP_WORK="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-cli-e2e.XXXXXX")"
trap 'rm -rf "${TMP_WORK}"' EXIT

# ---------------------------------------------------------------------------
# Suite 1: 16-rank divergent `iter` equivalence collapse + pset + step + stree
# ---------------------------------------------------------------------------
cat > "${TMP_WORK}/cli_iter_test.c" <<'EOF'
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
EOF

MPICC_BIN="mpicc"; [ -n "${CRAYPE_VERSION:-}" ] && MPICC_BIN="cc"   # CrayPE rejects mpicc
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer "${TMP_WORK}/cli_iter_test.c" -o "${TMP_WORK}/cli_iter_test"

cat > "${TMP_WORK}/suite1.dbg" <<EOF
# Launch 16 MPI ranks under wrapper control
run ${LAUNCH16} ${TMP_WORK}/cli_iter_test
break cli_iter_test.c:13
info break
continue
print iter
defset \$majority [0-6, 8-15]
defset \$lagging [7]
viewset
focus \$lagging
step
next
print next_val
stree
source
delete 1
focus \$all
continue
quit
EOF

OUT1="${TMP_WORK}/suite1.out"
./target/debug/mpidbg --batch -x "${TMP_WORK}/suite1.dbg" | tee "${OUT1}"

grep -Fq "[0-6, 8-15]: iter = 10" "${OUT1}"
grep -Fq "[7]: iter = 9" "${OUT1}"
grep -Fq "[7]: next_val = 90" "${OUT1}"
grep -Fq "advance_iter" "${OUT1}"

# ---------------------------------------------------------------------------
# Suite 2: Multi-node Slurm 2-node 8-rank `srun` session (`euclid` + `hajos`)
# ---------------------------------------------------------------------------
if ! command -v srun >/dev/null 2>&1; then
    echo "=== Suite 2 skipped (no Slurm here)"
    echo "=== WI-008 E2E CLI & Batch Script Suites PASSED ==="
    exit 0
fi
SRUN_OVERLAP_ARG=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
    # Nested steps inherit the outer step's CPU binding; without --cpu-bind=none newer Slurm
    # rejects them ("Unable to satisfy cpu bind request").
    SRUN_OVERLAP_ARG="--overlap --cpu-bind=none"
fi

cat > "${TMP_WORK}/suite2_slurm.dbg" <<'EOF'
break ring_c.c:26
continue
print size
locals
source
next
delete 1
continue
quit
EOF

OUT2="${TMP_WORK}/suite2.out"
./target/debug/mpidbg --batch -x "${TMP_WORK}/suite2_slurm.dbg" \
    run -- srun ${SRUN_OVERLAP_ARG} -p "${TEST_PARTITION}" -N "${MPIDBG_TEST_NODES:-2}" -n 8 -t 00:02:00 ./tests/mpi_fixtures/bin/ring_c \
    | tee "${OUT2}"

grep -Fq "[0-7]: size = 8" "${OUT2}"
grep -Fq "●►8" "${OUT2}"
grep -Fq "[0-7]: exited" "${OUT2}"
echo "=== WI-008 E2E CLI & Batch Script Suites PASSED ==="
