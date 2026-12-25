#!/usr/bin/env bash
# WI-070: the digest names a collective that some ranks skipped, with the call chain of both groups of ranks.
#   ./tests/e2e_collective_site.sh
# collective_site reduces through one helper (global_sum), so the MPI_Allreduce is issued from one line whichever
# caller got there. The last rank skips the reduction in finish() and is matched, from main(), with the other ranks'
# call from finish(). Only the call chain tells the two calls apart. Two controls must stay quiet: the fixed program,
# and rank-specific call sites with the same number of calls (if (rank == 0) MPI_Bcast(..) else MPI_Bcast(..)).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
SRC=tests/mpi_fixtures/collective_site.c
BIN="$PWD/tests/mpi_fixtures/bin/collective_site"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-site-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qE "Open MPI|OpenRTE"; then
    LAUNCH="mpirun --oversubscribe -np"
else
    LAUNCH="mpirun -np"
fi
fail() { echo "FAIL: $*"; echo "----- $1.out"; head -60 "${W}/${1}.out" 2>/dev/null; exit 1; }
line() { grep -n "SITE:$1" "${SRC}" | head -1 | cut -d: -f1; }
digest() {  # $1 = label, rest = fixture arguments
    local label="$1"; shift
    # shellcheck disable=SC2086
    timeout 120 ./target/debug/mpidbg --offline --agent --hang-timeout 3 --max-time 30 -o "${W}/${label}" \
        run --msgq -- ${LAUNCH} 4 "${BIN}" "$@" >"${W}/${label}.out" 2>"${W}/${label}.err" || true
}

H="$(line helper)"; F="$(line finish)"; CF="$(line call_finish)"; CM="$(line call_main)"
f=collective_site.c

echo "=== the last rank skips the reduction in finish()"
digest bug
cat "${W}/bug.out"
grep -q "COLLECTIVE CALL-SITE MISMATCH" "${W}/bug.out" || fail bug "no call-site mismatch in the digest"
# Frames in the file of the previous frame are shown by their line only (a.c:19 < 25 < 53).
grep -q "ranks \\[3\\] skipped the MPI_Allreduce at ${f}:${H} < ${F} < ${CF} that ranks \\[0-2\\] made; their next collective, at ${f}:${H} < ${CM}, was matched with it" "${W}/bug.out" ||
    fail bug "the skipped collective is not named with both call chains (helper:${H} < finish:${F} < main:${CF}, then helper < main:${CM})"

# The outcome line carries the short form (the frames where the chains differ) and must not be cut by the digest.
grep -m1 "Outcome" "${W}/bug.out" | grep -q "ranks \\[3\\] skipped the MPI_Allreduce at ${f}:${F} < ${CF}, so their later call at ${f}:${CM} was matched with ranks \\[0-2\\]" ||
    fail bug "the outcome line does not name the skipped call and the call it was matched with"

echo "=== control: everybody reduces in finish()"
digest fixed --fixed
grep -q "CALL-SITE" "${W}/fixed.out" && fail fixed "false positive on the correct program"
grep -q "completed" "${W}/fixed.out" || fail fixed "the correct program should complete"

echo "=== control: rank-specific call sites, same number of calls"
digest branch --branch
grep -q "CALL-SITE" "${W}/branch.out" && fail branch "false positive on a legal rank-specific call site"
grep -q "completed" "${W}/branch.out" || fail branch "the legal program should complete"

echo "PASS: e2e_collective_site"
