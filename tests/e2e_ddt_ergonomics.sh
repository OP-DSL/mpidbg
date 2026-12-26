#!/usr/bin/env bash
# End-to-end verification for DDT/TotalView ergonomics:
#   until, print /x & /t, assign, display/undisplay, and x/4wx (examine).
#   ./tests/e2e_ddt_ergonomics.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
MPICC_BIN="mpicc"; [ -n "${CRAYPE_VERSION:-}" ] && MPICC_BIN="cc"
if command -v mpirun >/dev/null 2>&1; then
    L="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np"
else
    L="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-ddt-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
fail() { echo "FAIL: $1"; tail -60 "${W}/out.txt"; exit 1; }

cat > "${W}/ddt_app.c" <<'C'
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int x = 10 + rank;
    int arr[4] = {1, 2, 0x10, 0x20};
    int mask = 10;
    int step = 0;
    step = 1;           /* UNTIL_LINE */
    x = x + 5;          /* STEP_LINE */
    step = 2;
    printf("rank=%d x=%d arr0=%d mask=%d step=%d\n", rank, x, arr[0], mask, step);
    MPI_Finalize();
    return 0;
}
C
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer -o "${W}/ddt_app" "${W}/ddt_app.c"
UL=$(grep -n UNTIL_LINE "${W}/ddt_app.c" | cut -d: -f1)

cat > "${W}/s.dbg" <<EOF
set wait-timeout 15
until ddt_app.c:${UL}
print /x mask
print /t mask
@[1] assign x = 99
print x
display x
next
next
undisplay 1
display
x/4wx arr
continue
quit
EOF

timeout 90 ./target/debug/mpidbg --batch -x "${W}/s.dbg" run -- ${L} 4 "${W}/ddt_app" > "${W}/out.txt" 2>&1 || true

grep -Eq "^\[0-3\]: stopped in main \(.*ddt_app\.c:${UL}\)" "${W}/out.txt" || fail "until did not stop at line ${UL}"
grep -Fq "[0-3]: mask = 0xa" "${W}/out.txt" || fail "print /x mask failed"
grep -Fq "[0-3]: mask = 0b1010" "${W}/out.txt" || fail "print /t mask failed"
grep -Fq "[1]: x = 99" "${W}/out.txt" || fail "@[1] assign x = 99 failed"
grep -Fq "[0]: x = 10" "${W}/out.txt" || fail "rank 0 x should remain 10"
grep -Fq "display #1 (x):" "${W}/out.txt" || fail "display #1 did not auto-evaluate after next"
grep -Fq "[1]: x = 104" "${W}/out.txt" || fail "display after step should show updated x=104 on rank 1"
grep -Fq "Removed display expression #1." "${W}/out.txt" || fail "undisplay 1 failed"
grep -Fq "(no display expressions)" "${W}/out.txt" || fail "display list should be empty after undisplay"
grep -Fq "0x00000001  0x00000002  0x00000010  0x00000020" "${W}/out.txt" || fail "x/4wx arr output mismatch"
echo "=== DDT/TotalView ergonomics E2E PASSED ==="
