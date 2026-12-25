#!/usr/bin/env bash
# Regression for DWARF-5 targets on sites whose system GDB predates DWARF 5 (GDB < 10),
# e.g. HPE Cray EX (CCE/clang default -gdwarf-5) with RHEL 8 `/usr/bin/gdb` 8.2:
#   1. default: daemon auto-selects a capable GDB (gcc-toolset / MPIDBG_GDB_CANDIDATES) and
#      file:line breakpoints really hit;
#   2. forced old GDB (MPIDBG_GDB=/usr/bin/gdb): breakpoint is reported PENDING with an
#      actionable reason instead of falsely claiming it was planted.
#   ./tests/e2e_gdb_dwarf_select.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins -q

if command -v mpirun >/dev/null 2>&1; then
    LAUNCH4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    LAUNCH4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
CC_BIN="mpicc"; [ -n "${CRAYPE_VERSION:-}" ] && CC_BIN="cc"

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-dwarf-e2e.XXXXXX")"
trap 'rm -rf "${W}"' EXIT
cat > "${W}/dw.c" <<'CEOF'
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int marker = rank + 100; /* line 6 */
    MPI_Finalize();
    return marker > 0 ? 0 : 1;
}
CEOF
${CC_BIN} -g -gdwarf-5 -O0 "${W}/dw.c" -o "${W}/dw"
printf 'break dw.c:7\ncontinue\nprint marker\nquit\n' > "${W}/s.dbg"

SYS_GDB_MAJOR="$(gdb --version | head -1 | awk '{print $NF}' | cut -d. -f1)"
echo "system gdb major: ${SYS_GDB_MAJOR}"

echo "== default selection"
./target/debug/mpidbg --batch -x "${W}/s.dbg" run -- ${LAUNCH4} "${W}/dw" 2>&1 | tee "${W}/a.out" | grep -E "Breakpoint|marker|PENDING|auto-selected" || true
grep -Fq "[0]: marker = 100" "${W}/a.out" && grep -Fq "[3]: marker = 103" "${W}/a.out" || { echo "FAIL: DWARF5 breakpoint did not hit"; exit 1; }
grep -q "PENDING" "${W}/a.out" && { echo "FAIL: unexpected PENDING with capable GDB"; exit 1; }

# Only LLVM-style DWARF 5 (clang/CCE: `.debug_str_offsets`) is unreadable by distro GDB 8.x;
# GCC's DWARF 5 is readable there, so the forced-old-GDB check applies only to such binaries.
readelf -SW "${W}/dw" > "${W}/sections.txt"   # (no `| grep -q`: SIGPIPE + pipefail = false)
if [ "${SYS_GDB_MAJOR}" -lt 10 ] && grep -q debug_str_offsets "${W}/sections.txt"; then
    echo "== forced MPIDBG_GDB=$(command -v gdb) (GDB ${SYS_GDB_MAJOR} < 10)"
    printf 'break dw.c:7\nquit\n' > "${W}/p.dbg"
    MPIDBG_GDB="$(command -v gdb)" ./target/debug/mpidbg --batch -x "${W}/p.dbg" run -- ${LAUNCH4} "${W}/dw" 2>&1 | tee "${W}/b.out" | grep -E "Breakpoint" || true
    grep -q "(PENDING: MPIDBG_GDB=.* cannot read DWARF 5 in dw" "${W}/b.out" || { echo "FAIL: no actionable PENDING diagnostic"; exit 1; }
fi
echo "=== DWARF/GDB selection E2E PASSED ==="
