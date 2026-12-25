#!/usr/bin/env bash
# End-to-end verification for WI-022 (rr record/replay + reverse execution across MPI ranks).
# rr needs hardware perf counters (perf_event_paranoid <= 1) and is not available on the Slurm nodes;
# run it on the `hell` workstation (shared home with cl; build on cl first):
#   bins'
#   cd ~/debugger && ./tests/e2e_rr_reverse.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v rr >/dev/null || { echo "rr not found (module gnu12 provides its libstdc++)"; exit 2; }
command -v mpirun >/dev/null || { echo "mpirun not found"; exit 2; }
[ "$(cat /proc/sys/kernel/perf_event_paranoid)" -le 1 ] || { echo "perf_event_paranoid must be <= 1 for rr"; exit 2; }

cargo build --bins
make -C tests/mpi_fixtures BIN_DIR=bin-hell cpu >/dev/null
BIN=./tests/mpi_fixtures/bin-hell/rr_corrupt
SRC=tests/mpi_fixtures/rr_corrupt.c
CL=$(grep -n CORRUPT_LINE "${SRC}" | cut -d: -f1)
XL=$(grep -n CRASH_LINE "${SRC}" | cut -d: -f1)
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-rr-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() { grep -Fq -- "$1" "${W}/$2" || { echo "FAIL: missing: $1"; tail -50 "${W}/$2"; exit 1; }; }
MPD=./target/debug/mpidbg
# rr 5.10 needs GDB >= ~12 (the system gdb 8.2 cannot parse its target description)
export MPIDBG_RR_GDB=${MPIDBG_RR_GDB:-/opt/rh/gcc-toolset-15/root/usr/bin/gdb}

echo "=== Suite 1: record 4 ranks (rank 2 segfaults late)"
timeout 240 ${MPD} record --out "${W}/trace" -- mpirun --oversubscribe -np 4 ${BIN} > "${W}/rec.out" 2>&1 || true
cat "${W}/rec.out" | tail -8
for r in 0 1 2 3; do [ -d "${W}/trace/rank-$r" ] || { echo "FAIL: no trace for rank $r"; exit 1; }; done
need "4 rank recording(s)" rec.out

echo "=== Suite 2: replay, run to the crash, then reverse-continue to the corrupting write"
cat > "${W}/s.dbg" <<EOT
set wait-timeout 60
continue
ranks
focus [2]
bt
watch -l table[3]
reverse-continue
print table[3]
reverse-continue
reverse-next
next
kill
quit
EOT
timeout 400 ${MPD} --batch -x "${W}/s.dbg" replay "${W}/trace" ${BIN} > "${W}/rep.out" 2>&1 || true
sed -n '/+ continue/,$p' "${W}/rep.out" | head -60
need "[2]: stopped in use_table (rr_corrupt.c:${XL})" rep.out
need "SIGSEGV" rep.out
need "stopped in corrupt_table (rr_corrupt.c:${CL})" rep.out
need "watchpoint #" rep.out
echo "=== WI-022 E2E rr reverse debugging PASSED ==="
