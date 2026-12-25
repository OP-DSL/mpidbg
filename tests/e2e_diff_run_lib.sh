#!/usr/bin/env bash
# WI-076: `mpidbg diff-run` traces the functions of the application's shared libraries, not only the executable's.
#   ./tests/e2e_diff_run_lib.sh
# silent_lib is silent_decomp's bug with everything in libsilentcore.so behind a thin executable (the layout of
# `lmp_mpi` over liblammps.so). The executable has nothing to trace; the library has the function that first uses the
# wrong ghost value. The report must name it, say which modules were traced, and not mention the C runtime or MPI.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
BIN="$PWD/tests/mpi_fixtures/bin/silent_lib"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-difflib-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qE "Open MPI|OpenRTE"; then
    LAUNCH="mpirun --oversubscribe -np"
else
    LAUNCH="mpirun -np"
fi
fail() { echo "FAIL: $*"; echo "----- report"; head -40 "${W}/report.out" 2>/dev/null; echo "----- stderr"; tail -15 "${W}/report.err" 2>/dev/null; exit 1; }

echo "=== the code is in the library: the executable has almost nothing in it"
ldd "${BIN}" | grep -q libsilentcore || fail "silent_lib is not linked against libsilentcore.so"
echo "=== right at 1 rank, wrong at 4"
# shellcheck disable=SC2086
${LAUNCH} 1 "${BIN}" | grep -q "^OK" || fail "np=1 should be correct"
# shellcheck disable=SC2086
if ${LAUNCH} 4 "${BIN}" >"${W}/np4.out" 2>&1; then fail "np=4 should exit with a mismatch"; fi
grep -q "MISMATCH" "${W}/np4.out" || fail "np=4 should report a mismatch"

echo "=== diff-run"
# shellcheck disable=SC2086
timeout 300 ./target/debug/mpidbg -o "${W}/out" diff-run --max-time 120 -- ${LAUNCH} 4 "${BIN}" \
    >"${W}/report.out" 2>"${W}/report.err" || fail "diff-run exited with an error"
cat "${W}/report.out"

grep -q "Differential Run: np=1 vs np=4" "${W}/report.out" || fail "no header"
grep -qE "Modules traced.*silent_lib.*libsilentcore\.so \([1-9]" "${W}/report.out" || fail "the report does not list the library among the modules traced"
first="$(grep -m1 -E '^1\. ' "${W}/report.out" || true)"
[ -n "${first}" ] || fail "no difference listed"
case "${first}" in
    *'`neighbor_avg`'*'240 calls in both runs'*) ;;
    *) fail "the first difference should be neighbor_avg (in the library) with 240 calls in both runs, got: ${first}" ;;
esac
grep -q "silent_lib_core.c" "${W}/report.out" || fail "the library's source file is not named"
# per-rank functions of the library are not differences of call counts
if grep -E '^[0-9]+\. `(fill_halo|partition)`' "${W}/report.out"; then fail "a per-rank function was reported as different"; fi
# nothing of the C runtime or MPI is traced
if grep -E '`(MPI_|PMPI_|ompi_|opal_|__libc|memcpy|malloc)' "${W}/report.out"; then fail "a runtime or MPI function was traced"; fi

echo "=== --match reaches the library too"
# shellcheck disable=SC2086
timeout 300 ./target/debug/mpidbg -o "${W}/out2" diff-run --max-time 120 --match neighbor_avg -- ${LAUNCH} 4 "${BIN}" \
    >"${W}/report.out" 2>"${W}/report.err" || fail "diff-run --match exited with an error"
first="$(grep -m1 -E '^1\. ' "${W}/report.out" || true)"
case "${first}" in
    *'`neighbor_avg`'*) ;;
    *) fail "--match neighbor_avg should still name neighbor_avg, got: ${first}" ;;
esac
grep -qE "Traced:\*\* 1 of 1 functions" "${W}/report.out" || fail "--match neighbor_avg should trace one function"

echo "e2e_diff_run_lib: OK"
