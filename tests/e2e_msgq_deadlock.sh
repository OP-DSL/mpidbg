#!/usr/bin/env bash
# End-to-end verification for WI-011 (MPI message queues + wait-for-graph deadlock detection).
#   ./tests/e2e_msgq_deadlock.sh
# Suite 1 uses only the MPI library's own mqs_* plugin (unmodified binary, no preload); suites 2-4
# add the PMPI tracker (`run --msgq`) for wait semantics and unexpected messages.
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu

if command -v mpirun >/dev/null 2>&1; then
    LAUNCH8="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe ${MPIDBG_MSGQ_MCA:-} -np 8"
else
    LAUNCH8="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 8"
fi
BIN=./tests/mpi_fixtures/bin/deadlock_p2p
export LAUNCH8
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-msgq-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
cat > "${W}/s.dbg" <<'EOF'
set wait-timeout 8
continue
interrupt
mqs
deadlock
kill
quit
EOF

run_case() {  # $1 = label, $2 = run flags ("" or --msgq), rest = launcher + fixture args
    local label="$1" flags="$2"; shift 2
    echo "=== ${label}"
    # shellcheck disable=SC2086
    timeout 180 ./target/debug/mpidbg --batch -x "${W}/s.dbg" run ${flags} -- "$@" \
        > "${W}/${label}.out" 2>&1 || true
    sed -n '/Message queues/,$p' "${W}/${label}.out" | head -60
}
need() {  # $1 = label, $2 = fixed string
    if ! grep -Fq -- "$2" "${W}/$1.out"; then
        echo "FAIL [$1]: missing: $2"; tail -40 "${W}/$1.out"
        exit 1
    fi
}

echo "=== Suite 1: Ssend ring, mqs DLL only (unmodified binary, no preload)"
run_case ring_dll "" ${LAUNCH8} ${BIN} --timeout 60
if grep -Fq "(mqs) [0-7]" "${W}/ring_dll.out" || [ "${MPIDBG_REQUIRE_MQS:-0}" = 1 ]; then
    need ring_dll "(mqs) [0-7]"
    need ring_dll "8 pending sends"
    need ring_dll "pending send -> 1    tag 77"
    need ring_dll "rank 7: blocked in MPI_Ssend"
    need ring_dll "cycle #1 (8 ranks): 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 0"
    need ring_dll "MPI_Ssend -> 1 tag 77 (MPI_COMM_WORLD)"
else
    echo "  SKIP DLL-only checks: this MPI exposes no usable mqs plugin:"
    grep -E "^note|error" "${W}/ring_dll.out" | head -3 || true
fi

echo "=== Suite 2: 2-rank receive/receive deadlock (PMPI tracker)"
run_case pair "--msgq" ${LAUNCH8} ${BIN} --pair --timeout 60
need pair "PMPI tracker [0-7]"
need pair "posted recv  <- 1    tag 5"
need pair "[2-7]: blocked in MPI_Barrier, queues empty"
need pair "cycle #1 (2 ranks): 0 -> 1 -> 0"
# Ranks 2-7 wait in MPI_Barrier for the stuck pair, so they are deadlocked too (as dependents).
need pair "DEADLOCK: 8 ranks can never proceed: [0-7]"
need pair "ranks [2-7] wait on deadlocked ranks [0-1]"

echo "=== Suite 3: tag mismatch -> unexpected message + cycle"
run_case tag "--msgq" ${LAUNCH8} ${BIN} --tag-mismatch --timeout 60
need tag "unexpected   <- 0    tag 6"
need tag "posted recv  <- 0    tag 5"
need tag "cycle #1 (2 ranks): 0 -> 1 -> 0"

echo "=== Suite 4: nonblocking ring (Irecv/Isend + MPI_Waitall, mismatched tags)"
run_case nbring "--msgq" ${LAUNCH8} ${BIN} --nb-ring --timeout 60
need nbring "rank 3: blocked in MPI_Waitall"
need nbring "unexpected   <- 2    tag 2"
need nbring "cycle #1 (8 ranks): 0 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 0"
need nbring "MPI_Waitall <- 7 tag 1 (MPI_COMM_WORLD)"

echo "=== Suite 5: TUI F8 MPI Message Queues & Deadlock Cycle view (pty)"
LAUNCH8="${LAUNCH8}" python3 -u tests/e2e_msgq_tui.py ./target/debug/mpidbg ${BIN}

if [ "${SLURM_JOB_NUM_NODES:-1}" -ge 2 ] && command -v srun >/dev/null 2>&1; then
    echo "=== Suite 6: Ssend ring across 2 nodes (srun), DLL + tracker"
    run_case ring2n "--msgq" srun --overlap --overcommit --cpu-bind=none -N 2 -n 8 -t 00:03:00 \
        ${BIN} --timeout 60
    need ring2n "cycle #1 (8 ranks): 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 0"
    need ring2n "unexpected   <- 0    tag 77"
else
    echo "=== Suite 6 skipped (needs a >= 2-node allocation)"
fi

echo "=== WI-011 E2E Message Queues & Deadlock Detection PASSED ==="
