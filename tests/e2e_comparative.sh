#!/usr/bin/env bash
# End-to-end verification for WI-020 (comparative debugging): a 4-rank job ($a) and an 8-rank job
# ($b) run the same 16x16 stencil with different decompositions (2x2 vs 4x2 blocks). `compare` steps
# both to each synchronised barrierpoint and pinpoints the (i, j) cell and timestep where
# |$a::u - $b::u| > 1e-6 (the 8-rank run has a planted 1e-3 error at (5, 9) from step 3).
#   ./tests/e2e_comparative.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
if command -v mpirun >/dev/null 2>&1; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
    L8="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 8"
else
    X="${MPIDBG_NESTED_SRUN_1N_EXTRA:-}"
    L4="srun --overlap --overcommit --cpu-bind=none $X -N 1 -n 4"
    L8="srun --overlap --overcommit --cpu-bind=none $X -N 1 -n 8"
fi
APP=./tests/mpi_fixtures/bin/compare_stencil
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-cmp-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() { grep -Fq -- "$1" "${W}/out" || { echo "FAIL: missing: $1"; tail -60 "${W}/out"; exit 1; }; }
refuse() { ! grep -Fq -- "$1" "${W}/out" || { echo "FAIL: unexpected: $1"; tail -60 "${W}/out"; exit 1; }; }
run() {
    printf '%s\n' "$@" > "${W}/s.dbg"
    timeout 300 ./target/debug/mpidbg --batch -x "${W}/s.dbg" > "${W}/out" 2>&1 || { echo "FAIL: mpidbg exited non-zero"; tail -60 "${W}/out"; exit 1; }
}
ARR="u local=10x10 halo=1 grid=cart('grid') b:local=6x10"

echo "=== Suite 1: step both jobs to divergence"
run 'set wait-timeout 20' \
    "job \$a run --msgq ${L4} ${APP}" 'break sync_point' 'continue' \
    "job \$b run --msgq ${L8} ${APP}" 'break sync_point' 'continue' \
    'job' \
    "compare \$a \$b ${ARR} eps=1e-6 steps=5 at=g_step" \
    'quit'
need "\$a: 4 rank(s)"
need "\$b: 8 rank(s)"
need "step 0: \$a == \$b on u 16x16 within eps=1e-6"
need "step 2: \$a == \$b on u 16x16 within eps=1e-6"
need "DIVERGED at step 3: 1 cell(s) of u 16x16 differ by more than eps=1e-6"
need "(5, 9): \$a="
need "g_step = 3"
refuse "step 4:"
echo "  ok: diverged at step 3, cell (5, 9)"

echo "=== Suite 2: a looser epsilon sees no difference"
run 'set wait-timeout 20' \
    "job \$a run --msgq ${L4} ${APP}" 'break sync_point' 'continue' \
    "job \$b run --msgq ${L8} ${APP}" 'break sync_point' 'continue' \
    "compare \$a \$b ${ARR} eps=1e-2 steps=5" \
    'quit'
need "step 5: \$a == \$b on u 16x16 within eps=1e-2"
refuse "DIVERGED"
echo "  ok: eps=1e-2 -> no divergence over 6 steps"

echo "ALL OK"
