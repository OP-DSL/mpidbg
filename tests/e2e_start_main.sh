#!/usr/bin/env bash
# `set start-at-main on` / `start`: ranks go from the startup hold to the start of C `main` or the
# Fortran `program` (MAIN__, listed under the program's name), where the TUI begins.
#   ./tests/e2e_start_main.sh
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
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-main-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
for app in array_decomp:main array_decomp_f:array_decomp_f; do
    bin=${app%%:*}; want=${app##*:}
    printf 'set wait-timeout 20\nset start-at-main on\nrun --msgq %s ./tests/mpi_fixtures/bin/%s\nbt\nkill\nquit\n' "$L" "$bin" > "${W}/s.dbg"
    timeout 120 ./target/debug/mpidbg --batch -x "${W}/s.dbg" > "${W}/out" 2>&1 || { cat "${W}/out"; exit 1; }
    grep -Eq "stopped in ${want} " "${W}/out" || { echo "FAIL: ${bin} did not stop in ${want}"; cat "${W}/out"; exit 1; }
    echo "  ok: ${bin} starts in ${want}"
done
# Regression: `bt` lists every thread; it must leave the user's thread selected, or the next
# `next` runs in a runtime (libevent/PMIx) thread and never returns.
printf 'set wait-timeout 20\nset start-at-main on\nrun %s ./tests/mpi_fixtures/bin/compare_stencil\nnext\nnext\nnext\nbt\nnext\nbt\nnext\nkill\nquit\n' "$L" > "${W}/s.dbg"
timeout 180 ./target/debug/mpidbg --batch -x "${W}/s.dbg" > "${W}/out" 2>&1 || { cat "${W}/out"; exit 1; }
if grep -Eq "event_base_loop|still running" "${W}/out"; then echo "FAIL: next ran in a non-main thread after bt"; cat "${W}/out"; exit 1; fi
echo "  ok: next after bt stays in the main thread"
echo "ALL OK"
