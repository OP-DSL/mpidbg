#!/usr/bin/env bash
# End-to-end verification for WI-017 (communicators, Cartesian topology, RMA windows).
#   ./tests/e2e_communicators.sh
# Fixture comm_topo, 8 ranks: grid = 2-D Cartesian (MPI_Dims_create(8) -> 4x2, rank = 2*c0 + c1),
# row = Cart_sub rows {0,1} {2,3} {4,5} {6,7}, half = Comm_split by rank/4 with reversed order
# (half rank 0 = world 3 and 7), plus window halo_win (8 KiB) on grid.
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
if command -v mpirun >/dev/null 2>&1; then
    LAUNCH8="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 8"
else
    LAUNCH8="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 8"
fi
BIN=./tests/mpi_fixtures/bin/comm_topo
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-comm-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() {
    if ! grep -Fq -- "$1" "${W}/out"; then
        echo "FAIL: missing: $1"; tail -60 "${W}/out"; exit 1
    fi
}

cat > "${W}/s.dbg" <<'EOT'
set wait-timeout 8
continue
interrupt
comms
comms translate half 0
comms translate world 5
comms translate grid 3
viewset comm('half')[0]
viewset comm('row')[1]
viewset comm('half')
viewset cart('grid')[*, 0]
viewset cart('grid')[3, *]
viewset cart('grid')[1..2, 1]
defset $col0 cart('grid')[*, 0]
@$col0 stree
@cart('grid')[0, *] stree
focus comm('half')[0]
viewset cart[*, 0]
kill
quit
EOT
timeout 240 ./target/debug/mpidbg --batch -x "${W}/s.dbg" run --msgq -- ${LAUNCH8} ${BIN} > "${W}/out" 2>&1 || true
cat "${W}/out" | sed -n '/communicator(s)/,$p' | head -90

need "8 communicator(s):"
need "MPI_COMM_WORLD"
need "cartesian 4x2 (fixed, periodic)"
need "1 RMA window(s):"
need "halo_win"
need "8192 B per rank"
need "half rank 0 = world rank 3"
need "half rank 0 = world rank 7"
need "grid rank 3 = world rank 3"
need "world rank 5 = rank 5 in grid coords (2, 1)"
need "world rank 5 = rank 1 in row"
need "world rank 5 = rank 2 in half"
need "[3, 7]"           # comm('half')[0]
need "[1, 3, 5, 7]"     # comm('row')[1]
need "[0-7]"            # comm('half') = everything
need "[0, 2, 4, 6]"     # cart('grid')[*, 0]
need "[6-7]"            # cart('grid')[3, *]
need "several Cartesian communicators (grid, row); use cart('name')[..]"  # unnamed cart is ambiguous
need "[3, 5]"           # cart('grid')[1..2, 1]
# Errors abort a batch script, so check each separately.
for bad in "viewset cart('grid')[*]|2-dimensional but 1 selectors" "viewset comm('nope')|no communicator named 'nope'" "viewset comm('half')[4]|outside communicator"; do
    printf 'set wait-timeout 8\ncontinue\ninterrupt\n%s\nkill\nquit\n' "${bad%%|*}" > "${W}/b.dbg"
    timeout 240 ./target/debug/mpidbg --batch -x "${W}/b.dbg" run --msgq -- ${LAUNCH8} ${BIN} > "${W}/out" 2>&1 || true
    need "${bad#*|}"
done
echo "=== WI-017 E2E communicators PASSED ==="
