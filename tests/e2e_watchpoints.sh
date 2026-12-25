#!/usr/bin/env bash
# End-to-end verification for WI-028 (parallel watchpoints).
#   ./tests/e2e_watchpoints.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
if command -v mpirun >/dev/null 2>&1; then
    LAUNCH4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    LAUNCH4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
BIN=./tests/mpi_fixtures/bin/watch_demo
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-watch-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() { grep -Fq -- "$1" "${W}/out" || { echo "FAIL: missing: $1"; tail -60 "${W}/out"; exit 1; }; }
run() {  # stdin = script
    cat > "${W}/s.dbg"
    timeout 240 ./target/debug/mpidbg --batch -x "${W}/s.dbg" run -- ${LAUNCH4} ${BIN} > "${W}/out" 2>&1 || true
    sed -n '/Watchpoint\|watchpoint/,$p' "${W}/out" | head -40
}

echo "=== Suite 1: global watch on all ranks, then a rank-scoped watch on the corrupted variable"
run <<'EOT'
set wait-timeout 8
break work
continue
watch counter
continue
info break
delete 2
@[2] watch guard
continue
ranks
info break
kill
quit
EOT
need "[0-3]: Watchpoint #2 on counter"
need "[0-3]: stopped in work"
need "watchpoint #2 \`counter\`: 0 -> 1"
need "[2]: Watchpoint #3 on guard"
need "[2]: stopped in work"
need "watchpoint #3 \`guard\`: 0 -> 99"
need "#3  watch"

echo "=== Suite 2: access watch + condition"
run <<'EOT'
set wait-timeout 8
break work
continue
awatch counter if counter > 3
continue
kill
quit
EOT
need "Access watchpoint #2 on counter if counter > 3"
need "watchpoint #2 \`counter\`"

echo "=== Suite 3: watch a local until its frame returns"
# Line 11 is past `acc = 0`: from the function entry, the stale stack value can add one stop.
run <<'EOT'
set wait-timeout 8
break watch_demo.c:11
continue
watch acc
continue
continue
continue
continue
continue
kill
quit
EOT
need "watchpoint #2 \`acc\`: 0 -> 1"
need "watchpoint #2 \`acc\`: 6 -> 10"
need "watchpoint #2 went out of scope"

echo "=== Suite 4: invalid expression reports an error per rank group"
run <<'EOT'
set wait-timeout 8
break work
continue
watch no_such_variable_xyz
kill
quit
EOT
need "error:"

echo "=== WI-028 E2E watchpoints PASSED ==="
