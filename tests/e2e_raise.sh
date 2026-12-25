#!/usr/bin/env bash
# WI-073: the digest keeps the frame that detected an error when the library unwinds it before the job aborts.
#   ./tests/e2e_raise.sh
# raise_unwind: rank 1 finds an invalid cell type in validate_cell; PetscError (a stand-in for PETSc's) is called there
# and again by every caller up to main, which calls MPI_Abort. Without the first-raise breakpoint the digest names main.
# Controls: --ok (completes), --handled (the error is raised and handled: the job completes and the raise is not
# reported), and --no-raise-break (the digest of the same failure without the capture).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
SRC=tests/mpi_fixtures/raise_unwind.c
BIN="$PWD/tests/mpi_fixtures/bin/raise_unwind"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-raise-e2e.XXXXXX")"
MPIDBG="$PWD/target/debug/mpidbg"
SID="raise$$"
cleanup() {
    "${MPIDBG}" session stop --id "${SID}" >/dev/null 2>&1 || true
    [ "${KEEP:-0}" = 1 ] || rm -rf "${W}"
}
trap cleanup EXIT

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qE "Open MPI|OpenRTE"; then
    LAUNCH="mpirun --oversubscribe -np 2"
else
    LAUNCH="mpirun -np 2"
fi
fail() { echo "FAIL: $*"; echo "----- $1.out"; head -70 "${W}/${1}.out" 2>/dev/null; exit 1; }
R="$(grep -n 'SITE:raise' "${SRC}" | head -1 | cut -d: -f1)"
f=raise_unwind.c
digest() {  # $1 = label, $2 = extra mpidbg flags (or ""), rest = fixture arguments
    local label="$1" flags="$2"; shift 2
    # shellcheck disable=SC2086
    timeout 120 "${MPIDBG}" --offline --agent ${flags} --hang-timeout 20 --max-time 90 -o "${W}/${label}" \
        run --msgq -- ${LAUNCH} "${BIN}" "$@" >"${W}/${label}.out" 2>"${W}/${label}.err" || true
}

echo "=== the error unwinds to main: the digest keeps the frame that found it"
digest bug ""
sed -n '/## 1/,/## 3/p' "${W}/bug.out" | head -24
grep -qF "first error raised in validate_cell (${f}:${R}) on rank(s) [1]" "${W}/bug.out" || fail bug "the outcome does not name the first raise (validate_cell, line ${R}, rank 1)"
grep -qF 'Primary Location:** `validate_cell ('"${f}:${R}"')`' "${W}/bug.out" || fail bug "the primary location is not the frame that detected the error"
grep -qF "=== First error raised on rank(s) [1] in validate_cell (${f}:${R}), via PetscError ===" "${W}/bug.out" || fail bug "no first-raise block"
grep -qF "distribute (${f}:" "${W}/bug.out" && grep -qF "build_mesh (${f}:" "${W}/bug.out" || fail bug "the stack at the raise does not show the callers"
grep -qF "[1]: cell = 9" "${W}/bug.out" && grep -qF "[1]: ntypes = 4" "${W}/bug.out" || fail bug "the locals of validate_cell are missing"
grep -qF "=== The job then failed:" "${W}/bug.out" || fail bug "the final failure is not reported after the raise"
grep -q "invalid cell type" "${W}/bug.out" || fail bug "the library's message (stderr) is missing"

echo "=== the breakpoint is armed because the executable has PetscError, and only then"
grep -q "armed 1 first-raise breakpoint(s): PetscError" "${W}/bug.json" || fail bug "the logbook does not record the armed breakpoint"
PLAIN="$PWD/tests/mpi_fixtures/bin/prov_null"
# shellcheck disable=SC2086
timeout 120 "${MPIDBG}" --offline --agent --hang-timeout 20 --max-time 90 -o "${W}/plain" \
    run --msgq -- ${LAUNCH} "${PLAIN}" --fixed >"${W}/plain.out" 2>"${W}/plain.err" || true
grep -q "completed" "${W}/plain.out" || fail plain "prov_null --fixed should complete"
grep -q "first-raise" "${W}/plain.json" && fail plain "breakpoints armed for a program without a raise function"

echo "=== control: without the first-raise breakpoint the digest cannot name the frame"
digest noraise "--no-raise-break"
grep -q "First error raised" "${W}/noraise.out" && fail noraise "a raise block without the breakpoint"
grep -q 'Primary Location.*validate_cell' "${W}/noraise.out" && fail noraise "the location should not be validate_cell without the capture"

echo "=== control: no error, the job completes"
digest ok "" --ok
grep -q "completed" "${W}/ok.out" || fail ok "the correct program should complete"
grep -q "First error raised" "${W}/ok.out" && fail ok "a raise block for a job without an error"

echo "=== control: an error that is raised and handled is not reported when the job completes"
digest handled "" --handled
grep -q "completed" "${W}/handled.out" || fail handled "the job that handles its error should complete"
grep -q "First error raised" "${W}/handled.out" && fail handled "a handled error reported for a job that recovered"

echo "=== session: raise arms the breakpoints, continue stops at the raise, frame user is the failing frame"
# shellcheck disable=SC2086
"${MPIDBG}" session start --id "${SID}" --hang-timeout 20 -- ${LAUNCH} "${BIN}" >"${W}/sess.start" 2>&1
{
    for c in "raise" "continue" "frame user" "locals" "raise off"; do
        echo "\$ ${c}"
        timeout 60 "${MPIDBG}" session exec --id "${SID}" "${c}" 2>&1 || true
    done
} >"${W}/sess.out"
"${MPIDBG}" session stop --id "${SID}" >/dev/null 2>&1 || true
grep -q "Armed 4 first-raise breakpoint" "${W}/sess.out" || fail sess "raise did not arm the default breakpoints"
grep -q "stopped in PetscError" "${W}/sess.out" || fail sess "continue did not stop at the raise"
grep -qF "validate_cell (${f}:${R})" "${W}/sess.out" || fail sess "frame user is not the frame that called PetscError"
grep -qF "[1]: cell = 9" "${W}/sess.out" || fail sess "the locals of the failing frame are missing"

echo "PASS: e2e_raise"
