#!/usr/bin/env bash
# `set start-at mpi-init|main|hold`: where `run` leaves the ranks. Default: right after MPI_Init returns
# (the ranks freeze themselves in crash_guard, no GDB involved), so MPI start-up is part of `run`.
#   ./tests/e2e_start_at.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
if [ -n "${MPIDBG_E2E_LAUNCH4:-}" ]; then
    L="${MPIDBG_E2E_LAUNCH4}"
elif command -v mpirun >/dev/null 2>&1; then
    L="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    L="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-startat-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
run_script() { # name, body
    printf '%s\n' "$2" > "${W}/$1.dbg"
    timeout 300 ./target/debug/mpidbg --batch -x "${W}/$1.dbg" > "${W}/$1.out" 2>&1 || { cat "${W}/$1.out"; echo "FAIL: $1"; exit 1; }
}
for app in array_decomp:main array_decomp_f:array_decomp_f; do
    bin=${app%%:*}; want=${app##*:}
    # default: after MPI_Init
    run_script "init_$bin" "set wait-timeout 60
run $L ./tests/mpi_fixtures/bin/$bin
bt
next
kill
quit"
    grep -q "Stopped after MPI_Init" "${W}/init_$bin.out" || { cat "${W}/init_$bin.out"; echo "FAIL: $bin did not stop after MPI_Init"; exit 1; }
    grep -Eq "stopped in ${want} " "${W}/init_$bin.out" || { cat "${W}/init_$bin.out"; echo "FAIL: $bin bt not in ${want}"; exit 1; }
    if grep -q "still running" "${W}/init_$bin.out"; then cat "${W}/init_$bin.out"; echo "FAIL: next after MPI_Init hung"; exit 1; fi
    echo "  ok: ${bin} stops after MPI_Init (in ${want})"
    # hold: process entry
    run_script "hold_$bin" "set start-at hold
run $L ./tests/mpi_fixtures/bin/$bin
bt
kill
quit"
    grep -q "Launched & held at startup" "${W}/hold_$bin.out" && ! grep -q "Stopped after MPI_Init" "${W}/hold_$bin.out" || { cat "${W}/hold_$bin.out"; echo "FAIL: hold mode"; exit 1; }
    echo "  ok: ${bin} start-at hold stays at the entry"
    # main
    run_script "main_$bin" "set start-at main
run $L ./tests/mpi_fixtures/bin/$bin
bt
kill
quit"
    grep -Eq "stopped in ${want} " "${W}/main_$bin.out" || { cat "${W}/main_$bin.out"; echo "FAIL: ${bin} start-at main"; exit 1; }
    echo "  ok: ${bin} start-at main stops in ${want}"
done
# A rank that continues to completion after the stop (the freeze must end with SIGCONT)
run_script finish "set wait-timeout 90
run $L ./tests/mpi_fixtures/bin/ring_c
continue
quit"
grep -q "exited" "${W}/finish.out" || { cat "${W}/finish.out"; echo "FAIL: ring_c did not run to exit after the MPI_Init stop"; exit 1; }
echo "  ok: continue from the MPI_Init stop runs to exit"
echo "ALL OK"
