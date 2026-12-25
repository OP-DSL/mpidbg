#!/usr/bin/env bash
# End-to-end verification for WI-019 (distributed array slicer): 16 ranks on a 4x4 Cartesian grid,
# C (row-major) and Fortran (column-major) local blocks with a 1-cell halo, stitched into a heatmap
# and a .npy file that is checked cell by cell.
#   ./tests/e2e_array_viewer.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
if command -v mpirun >/dev/null 2>&1; then
    LAUNCH16="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 16"
else
    LAUNCH16="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 16"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-array-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() { grep -Fq -- "$1" "${W}/out" || { echo "FAIL: missing: $1"; tail -60 "${W}/out"; exit 1; }; }
session() {  # $1 = fixture, stdin = commands between interrupt and kill
    { printf 'set wait-timeout 10\ncontinue\ninterrupt\n'; cat; printf 'kill\nquit\n'; } > "${W}/s.dbg"
    timeout 300 ./target/debug/mpidbg --batch -x "${W}/s.dbg" run --msgq -- ${LAUNCH16} "$1" > "${W}/out" 2>&1 || true
    sed -n '/ global /,$p' "${W}/out" | head -50
}
# check_npy <file> <rows> <cols> <expr>: every cell of the stitched array must equal expr(i, j)
check_npy() {
python3 - "$@" <<'PY'
import struct, sys
f, rows, cols, expr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
b = open(f, 'rb').read()
assert b[:6] == b'\x93NUMPY', 'bad magic'
hl = struct.unpack('<H', b[8:10])[0]
hdr = b[10:10+hl].decode()
assert "'descr': '<f8'" in hdr and "'fortran_order': False" in hdr and f"'shape': ({rows}, {cols})" in hdr, hdr
vals = struct.unpack(f'<{rows*cols}d', b[10+hl:])
import math
bad = 0
for i in range(rows):
    for j in range(cols):
        want = eval(expr)
        got = vals[i*cols+j]
        if not ((math.isnan(want) and math.isnan(got)) or want == got):
            bad += 1
            if bad < 5: print('mismatch', i, j, got, want)
assert bad == 0, f'{bad} mismatching cells (halo leaked or blocks misplaced)'
print(f'  ok: {f.split("/")[-1]} {rows}x{cols} matches {expr}')
PY
}

echo "=== Suite 1: C row-major 4x4 ranks, halo 1 -> 12x16, NaN at (7, 9)"
session ./tests/mpi_fixtures/bin/array_decomp <<EOT
array u local=5x6 halo=1 grid=cart('grid') save=${W}/u_c.npy
array u local=5x6 halo=1 grid=4x4 view=stats
array u local=5x6 halo=1 grid=cart('grid') where=nan
array u local=5x6 halo=1 grid=cart('grid') where=\$val>=11000
array u local=5x6 halo=1 grid=cart('grid') view=table save=${W}/u_c.csv
EOT
need "u global 12x16"
need "saved npy (192 cells)"
need "NaN 1"
need "1 cell(s) match; first: (7, 9)"
need "16 cell(s) match"
need "scale: ' ' = 0"
check_npy "${W}/u_c.npy" 12 16 "float('nan') if (i,j)==(7,9) else 1000.0*i+j"
head -1 "${W}/u_c.csv" | grep -q "^0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15$" || { echo "FAIL: csv row 0"; exit 1; }

echo "=== Suite 2: Fortran column-major 4x4 ranks, u(0:5,0:4) halo 1 -> 16x12"
session ./tests/mpi_fixtures/bin/array_decomp_f <<EOT
array '&fields::u(0,0)' local=6x5 halo=1 grid=cart('grid') order=f save=${W}/u_f.npy
array '&fields::u(0,0)' local=6x5 halo=1 grid=cart('grid') order=f view=stats
EOT
need "global 16x12"
need "saved npy (192 cells)"
need "min 0 max 15011"
check_npy "${W}/u_f.npy" 16 12 "1000.0*i+j"

echo "=== Suite 3: errors"
session ./tests/mpi_fixtures/bin/array_decomp <<EOT
array u local=5x6 halo=3 grid=cart('grid')
array u local=5x6 halo=1 grid=cart('nope')
EOT
grep -Fq "no interior after stripping" "${W}/out" || grep -Fq "halo=3" "${W}/out" || { echo "FAIL: halo error"; tail -20 "${W}/out"; exit 1; }
echo "=== WI-019 E2E array viewer PASSED ==="
