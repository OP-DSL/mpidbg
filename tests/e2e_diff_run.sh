#!/usr/bin/env bash
# WI-060, WI-075: `mpidbg diff-run` leads to the function where a decomposition-dependent wrong result first shows.
#   ./tests/e2e_diff_run.sh
# silent_decomp is right at one rank and wrong at four, with nothing to see at the end of the run. diff-run runs it at
# both rank counts, counts the application's function calls and return values, and names the first function whose
# results differ.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
BIN="$PWD/tests/mpi_fixtures/bin/silent_decomp"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-diffrun-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qE "Open MPI|OpenRTE"; then
    LAUNCH="mpirun --oversubscribe -np"
else
    LAUNCH="mpirun -np"
fi
fail() { echo "FAIL: $*"; echo "----- report"; cat "${W}/report.out" 2>/dev/null | head -40; echo "----- stderr"; tail -15 "${W}/report.err" 2>/dev/null; exit 1; }

echo "=== the program is right at 1 rank and wrong at 4"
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
# The first difference is the function that first uses the wrong ghost value.
first="$(grep -m1 -E '^1\. ' "${W}/report.out" || true)"
[ -n "${first}" ] || fail "no difference listed"
case "${first}" in
    *'`neighbor_avg`'*'240 calls in both runs'*) ;;
    *) fail "the first difference should be neighbor_avg with 240 calls in both runs, got: ${first}" ;;
esac
grep -q "silent_decomp.c" "${W}/report.out" || fail "the file of the function is not named"
# A function that is called once per rank must not be reported as a difference of call counts.
if grep -E '^[0-9]+\. `(fill_halo|partition)`' "${W}/report.out"; then fail "a per-rank function was reported as different"; fi

echo "=== the same, when the value is written through a pointer (silent_outparam)"
OUT="$PWD/tests/mpi_fixtures/bin/silent_outparam"
# shellcheck disable=SC2086
${LAUNCH} 1 "${OUT}" | grep -q "^OK" || fail "silent_outparam: np=1 should be correct"
# shellcheck disable=SC2086
if ${LAUNCH} 4 "${OUT}" >"${W}/op4.out" 2>&1; then fail "silent_outparam: np=4 should exit with a mismatch"; fi
# shellcheck disable=SC2086
timeout 300 ./target/debug/mpidbg -o "${W}/out3" diff-run --max-time 120 -- ${LAUNCH} 4 "${OUT}" \
    >"${W}/report.out" 2>"${W}/report.err" || fail "diff-run exited with an error (silent_outparam)"
cat "${W}/report.out"
first="$(grep -m1 -E '^1\. ' "${W}/report.out" || true)"
case "${first}" in
    *'`smooth_cell`'*'240 calls in both runs'*'the value written through `out`'*) ;;
    *) fail "the first difference should be the value smooth_cell wrote through out, got: ${first}" ;;
esac
grep -qE "[1-9][0-9]* pointer parameters read back" "${W}/report.out" || fail "the report does not say that pointer parameters were read back"

echo "=== a launch without a rank count is refused with a hint"
set +e
./target/debug/mpidbg -o "${W}/out2" diff-run -- "${BIN}" >"${W}/none.out" 2>"${W}/none.err"
rc=$?
set -e
[ "${rc}" -ne 0 ] || fail "a launch without a rank count should be refused"
grep -q "ref-cmd" "${W}/none.err" || fail "the refusal should mention --ref-cmd"

echo "e2e_diff_run: OK"
