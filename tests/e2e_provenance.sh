#!/usr/bin/env bash
# WI-061: at a fault, the digest (and the `provenance` session command) lists the calls whose results feed the
# faulting statement, with their per-rank values, and names the callee that is wrong.
#   ./tests/e2e_provenance.sh
# prov_null: rank 1 dereferences the NULL that column_value() returns, because column_is_owned() compares a global
# column index with the local count. The fault is in assemble(); the digest must name column_value() with NULL, the
# neighbour whose lookup returned a pointer that cannot be one (`invalid pointer 0xa`: the struct field before the
# array was read as a pointer), and column_is_owned() with the per-rank value of the ownership test.
# Controls: --fixed (completes: nothing to report) and --plain (a NULL local: no call feeds the statement).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
SRC=tests/mpi_fixtures/prov_null.c
BIN="$PWD/tests/mpi_fixtures/bin/prov_null"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-prov-e2e.XXXXXX")"
MPIDBG="$PWD/target/debug/mpidbg"
SID="prov$$"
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
fail() { echo "FAIL: $*"; echo "----- $1.out"; head -60 "${W}/${1}.out" 2>/dev/null; exit 1; }
line() { grep -n "SITE:$1" "${SRC}" | head -1 | cut -d: -f1; }
digest() {  # $1 = label, rest = fixture arguments
    local label="$1"; shift
    # shellcheck disable=SC2086
    timeout 120 "${MPIDBG}" --offline --agent --hang-timeout 5 --max-time 60 -o "${W}/${label}" \
        run --msgq -- ${LAUNCH} "${BIN}" "$@" >"${W}/${label}.out" 2>"${W}/${label}.err" || true
}
session() {  # $1 = label, rest = fixture arguments; runs continue, frame user, provenance
    local label="$1"; shift
    # shellcheck disable=SC2086
    "${MPIDBG}" session start --id "${SID}" --hang-timeout 5 -- ${LAUNCH} "${BIN}" "$@" >"${W}/${label}.start" 2>&1
    {
        for c in "continue" "frame user" "provenance"; do
            echo "\$ ${c}"
            timeout 60 "${MPIDBG}" session exec --id "${SID}" "${c}" 2>&1 || true
        done
    } >"${W}/${label}.out"
    "${MPIDBG}" session stop --id "${SID}" >/dev/null 2>&1 || true
}
F="$(line fault)"; D="$(grep -n '^static int column_is_owned' "${SRC}" | head -1 | cut -d: -f1)"
V="$(grep -n '^const double \*column_value' "${SRC}" | head -1 | cut -d: -f1)"
f=prov_null.c

check_bug() {  # $1 = label of the output to check
    local o="${W}/${1}.out"
    grep -qF "=== Value provenance of ${f}:${F} (assemble)" "${o}" || fail "$1" "no provenance block for the faulting statement (line ${F})"
    grep -qF "  column_value(m, g) [${f}:${V}] = NULL on [1]" "${o}" || fail "$1" "column_value(m, g) is not reported as NULL on rank 1"
    grep -qF "  column_value(m, g - 1) [${f}:${V}] = invalid pointer 0xa on [1]" "${o}" ||
        fail "$1" "the neighbour lookup that returned a non-pointer is not reported"
    grep -qF "inside column_value: column_is_owned(m, g) [${f}:${D}] = 0 on [1]" "${o}" ||
        fail "$1" "column_is_owned(m, g) is not named with its value"
    grep -qF "inside column_value: column_is_owned(m, g - 1) [${f}:${D}] = 1 on [1]" "${o}" ||
        fail "$1" "column_is_owned(m, g - 1) = 1 (a column of rank 0 reported as owned) is not shown"
}

echo "=== the bug: digest"
digest bug
sed -n '/Value provenance/,/^\[1\]/p' "${W}/bug.out" | head -12
grep -q "SIGSEGV" "${W}/bug.out" || fail bug "the run did not fault"
check_bug bug

echo "=== the bug: provenance session command"
session sbug
check_bug sbug

echo "=== control: a correct ownership test completes, nothing to report"
digest fixed --fixed
grep -q "completed" "${W}/fixed.out" || fail fixed "the correct program should complete"
grep -q "Value provenance" "${W}/fixed.out" && fail fixed "provenance reported for a program that did not fault"

echo "=== control: a NULL local has no call behind it"
digest plain --plain
grep -q "SIGSEGV" "${W}/plain.out" || fail plain "the --plain run should fault"
grep -q "Value provenance" "${W}/plain.out" && fail plain "provenance block in a digest where no call feeds the statement"
session splain --plain
grep -q "No user-function calls feed ${f}:$(line plain)" "${W}/splain.out" || fail splain "the session command should say that no call feeds the statement"

echo "PASS: e2e_provenance"
