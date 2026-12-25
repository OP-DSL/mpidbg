#!/usr/bin/env bash
# WI-062: the digest names a message that was matched in the round before the one its sender posted it in, and
# `--repeat` runs a job until it fails.
#   ./tests/e2e_wrong_round.sh
# nbx_tag_reuse is the nonblocking-consensus exchange with one tag for every round: rank 0 is slow to notice the first
# barrier has finished, rank 1 starts round 2 and rank 0 receives its round-2 message in round 1. Controls: a tag per
# round (--fixed), and split-phase code that receives a message sent after the barrier before noticing the barrier
# (--split: one message, one epoch).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
SRC=tests/mpi_fixtures/nbx_tag_reuse.c
BIN="$PWD/tests/mpi_fixtures/bin/nbx_tag_reuse"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-round-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT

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
    timeout 120 ./target/debug/mpidbg --offline --agent --hang-timeout 5 --max-time 60 -o "${W}/${label}" \
        run --msgq -- ${LAUNCH} "${BIN}" "$@" >"${W}/${label}.out" 2>"${W}/${label}.err" || true
}
S="$(line send)"; R="$(line recv)"; f=nbx_tag_reuse.c

echo "=== one tag for every round"
digest bug
cat "${W}/bug.out"
grep -q "MESSAGE MATCHED IN THE WRONG ROUND" "${W}/bug.out" || fail bug "no wrong-round finding in the digest"
grep -q "tag 77: rank 1's message #2 (sent at ${f}:${S} after 1 collective(s)) was received by rank 0 at ${f}:${R} after only 0" "${W}/bug.out" ||
    fail bug "the finding does not name the send (line ${S}), the receive (line ${R}) and the epochs"
grep -q "the next round was matched in this one (tag used in epochs 0, 1)" "${W}/bug.out" || fail bug "the tag reuse is not named"

echo "=== control: a tag per round"
digest fixed --fixed
grep -q "WRONG ROUND" "${W}/fixed.out" && fail fixed "false positive on the correct program"
grep -q "completed" "${W}/fixed.out" || fail fixed "the correct program should complete"

echo "=== control: split-phase code, one message in one epoch"
digest split --split
grep -q "WRONG ROUND" "${W}/split.out" && fail split "false positive on legal split-phase code"
grep -q "completed" "${W}/split.out" || fail split "the legal program should complete"

echo "=== --repeat: a failing job stops at the first failure, a correct one runs to the end"
# shellcheck disable=SC2086
timeout 300 ./target/debug/mpidbg --agent --repeat 3 --hang-timeout 5 --max-time 60 -o "${W}/rep_bug" \
    run --msgq -- ${LAUNCH} "${BIN}" >"${W}/rep_bug.out" 2>"${W}/rep_bug.err" || true
grep -q "run 1 of up to 3 did not complete (fault)" "${W}/rep_bug.out" || fail rep_bug "--repeat did not stop at the first failing run"
grep -q "MESSAGE MATCHED IN THE WRONG ROUND" "${W}/rep_bug.out" || fail rep_bug "--repeat did not print the failing run's digest"
# shellcheck disable=SC2086
timeout 300 ./target/debug/mpidbg --agent --repeat 3 --hang-timeout 5 --max-time 60 -o "${W}/rep_ok" \
    run --msgq -- ${LAUNCH} "${BIN}" --fixed >"${W}/rep_ok.out" 2>"${W}/rep_ok.err" || true
grep -q "all 3 runs completed" "${W}/rep_ok.out" || fail rep_ok "--repeat should report that all runs completed"

echo "=== --jitter reaches the ranks (tracker) and the run still completes"
# shellcheck disable=SC2086
timeout 120 ./target/debug/mpidbg --offline --agent --jitter 500 --hang-timeout 5 --max-time 60 -o "${W}/jit" \
    run --msgq -- ${LAUNCH} "${BIN}" --fixed >"${W}/jit.out" 2>"${W}/jit.err" || true
grep -q "completed" "${W}/jit.out" || fail jit "a correct program must complete under jitter"

echo "PASS: e2e_wrong_round"
