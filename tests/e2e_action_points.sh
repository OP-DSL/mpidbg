#!/usr/bin/env bash
# End-to-end verification for WI-012 (barrierpoints, tracepoints, conditional breakpoints).
#   ./scripts/remote.sh slurm-cpu -N 2 -n 2 -c 12 -- './tests/e2e_action_points.sh'
# (>= 20 CPUs on the first node: the tracepoint slowdown check is meaningless when 8 ranks plus
#  their GDBs are oversubscribed, because compute time is wall-clock inside the work loop.)
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu

if command -v mpirun >/dev/null 2>&1; then
    LAUNCH8="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 8"
else
    LAUNCH8="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 8"
fi
BIN=./tests/mpi_fixtures/bin/action_points
SRC=tests/mpi_fixtures/action_points.c
BL=$(grep -n "BARRIER_LINE" "${SRC}" | cut -d: -f1)
TL=$(grep -n "TRACE_LINE" "${SRC}" | cut -d: -f1)
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-ap-e2e.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

barrier_suite() {  # $1 = label, rest = launcher
    local label="$1"; shift
    cat > "${W}/barrier.dbg" <<EOF
barrier action_points.c:${BL}
continue
info break
ranks
continue
quit
EOF
    local t0 t1
    t0=$(date +%s.%N)
    ./target/debug/mpidbg --batch -x "${W}/barrier.dbg" run -- "$@" ${BIN} --skew --iters 2 --work 1000 \
        | tee "${W}/barrier_${label}.out"
    t1=$(date +%s.%N)
    grep -Fq "Barrierpoint #1 complete: [0-7] arrived and are held together" "${W}/barrier_${label}.out"
    grep -Fq "[0-7]: stopped in main (action_points.c:${BL})" "${W}/barrier_${label}.out"
    grep -Fq "arrived [0-7] of [0-7]" "${W}/barrier_${label}.out"
    grep -Fq "[0-7]: exited" "${W}/barrier_${label}.out"
    echo "  barrier suite (${label}) wall time: $(echo "$t1 - $t0" | bc)s"
}

echo "=== Suite 1: barrierpoint holds skewed ranks (rank*50ms) and releases them together"
barrier_suite single ${LAUNCH8}

echo "=== Suite 2: tracepoint over 100 iterations, <5% slowdown outside the traced line"
# Baseline = identical launch path through mpidbg (same binding/oversubscription), no tracepoint,
# so the comparison isolates the tracepoint's cost outside the traced line.
printf 'continue\nquit\n' > "${W}/base.dbg"
./target/debug/mpidbg --batch -x "${W}/base.dbg" run -- ${LAUNCH8} ${BIN} --timing "${W}/base.txt" >/dev/null
cat > "${W}/trace.dbg" <<EOF
trace action_points.c:${TL} i, val
continue
tracelog 5000
quit
EOF
./target/debug/mpidbg --batch -x "${W}/trace.dbg" run -- ${LAUNCH8} ${BIN} --timing "${W}/traced.txt" \
    > "${W}/trace.out"
grep -E "Tracepoint #1|captured|exited" "${W}/trace.out"
python3 - "${W}/trace.out" "${W}/base.txt" "${W}/traced.txt" "$(nproc)" <<'PYEOF'
import re, sys
out, base_f, traced_f, ncpu = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
seen = {}
for line in open(out):
    m = re.match(r"trace#1 \[([0-9, -]+)\]: i=(\d+), val=", line)
    if not m:
        continue
    ranks = set()
    for part in m.group(1).split(","):
        a, _, b = part.strip().partition("-")
        ranks.update(range(int(a), int(b or a) + 1))
    seen.setdefault(int(m.group(2)), set()).update(ranks)
missing = [i for i in range(100) if seen.get(i) != set(range(8))]
records = sum(1 for l in open(out) if l.startswith("trace#1 "))
# First field: slowest rank's median per-iteration compute time (robust on shared nodes).
base, traced = float(open(base_f).read().split()[0]), float(open(traced_f).read().split()[0])
slow = (traced - base) / base * 100.0
print("  trace records=%d iterations covered=%d/100 (all 8 ranks each)" % (records, 100 - len(missing)))
print("  median per-iteration compute outside traced line: baseline %.3fms, traced %.3fms -> %+.2f%%" % (base * 1e3, traced * 1e3, slow))
assert not missing, "iterations missing rank coverage: %s" % missing[:10]
assert records < 800, "snapshots were not rank-aggregated (%d records)" % records
if ncpu < int(__import__("os").environ.get("MPIDBG_SLOWDOWN_MIN_CPUS", "20")):
    print("  SKIP slowdown assertion: only %d CPUs here (< 20: 8 ranks + 8 GDBs + daemon contend)" % ncpu)
else:
    assert slow < 5.0, "slowdown %.2f%% >= 5%%" % slow
PYEOF

echo "=== Suite 3: expression-conditional breakpoint (i == 42 || val != val)"
cat > "${W}/cond.dbg" <<EOF
break action_points.c:${TL} if i == 42 || val != val
continue
print i
delete 1
continue
quit
EOF
./target/debug/mpidbg --batch -x "${W}/cond.dbg" run -- ${LAUNCH8} ${BIN} --iters 60 --work 1000 | tee "${W}/cond.out"
grep -Fq "[0-7]: i = 42" "${W}/cond.out"
grep -Fq "[0-7]: exited" "${W}/cond.out"

echo "=== Suite 5: a tracepoint whose expression fails records an error and never hangs the job"
printf 'trace action_points.c:%s i, nosuchvar\ncontinue\ntracelog 5\nquit\n' "${TL}" > "${W}/bad.dbg"
timeout 120 ./target/debug/mpidbg --batch -x "${W}/bad.dbg" run -- ${LAUNCH8} ${BIN} --iters 3 --work 1000 | tee "${W}/bad.out" | grep -E "exited|<error" | head -3
grep -Fq "[0-7]: exited" "${W}/bad.out"
grep -Fq "<error: No symbol" "${W}/bad.out"

if [ "${SLURM_JOB_NUM_NODES:-1}" -ge 2 ] && command -v srun >/dev/null 2>&1; then
    echo "=== Suite 4: barrierpoint across 2 nodes"
    barrier_suite twonode srun --overlap --overcommit --cpu-bind=none -N 2 -n 8 -t 00:02:00
else
    echo "=== Suite 4 skipped (needs a >= 2-node allocation)"
fi

echo "=== WI-012 E2E Action Point Suites PASSED ==="
