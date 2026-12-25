#!/usr/bin/env bash
# End-to-end verification for Phase 8 memory debugging:
#   - WI-077: heap allocation sites (`heap` + `heap sites`, cumulative bytes, rank-asymmetric leak site)
#   - WI-081: pre-OOM node memory threshold (`run --heap --mem-threshold 48M`) stopping job + digest
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

if command -v mpirun >/dev/null 2>&1; then
    if mpirun --version 2>&1 | grep -qiE "Open MPI|OpenRTE|prterun"; then
        L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
    else
        L4="mpirun -np 4"
    fi
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-mem-p8.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
${MPICC} -g -O0 -fno-omit-frame-pointer -Wall -Wextra -std=c11 \
    -o "${W}/heap_leak_sites" tests/mpi_fixtures/heap_leak_sites.c

echo "=== 1. WI-077: interactive/batch heap + heap sites on rank-1 leak"
cat > "${W}/sites.dbg" <<'DBG'
break checkpoint_stop
continue
heap
heap sites
quit
DBG
./target/debug/mpidbg --batch -x "${W}/sites.dbg" run --heap -- ${L4} "${W}/heap_leak_sites" > "${W}/sites.out" 2>&1
cat "${W}/sites.out"
grep -q "LEAK? rank 1:" "${W}/sites.out" || { echo "FAIL: missing LEAK? rank 1"; exit 1; }
grep -q "cum alloc" "${W}/sites.out" || { echo "FAIL: missing cumulative bytes in heap report"; exit 1; }
grep -q "leak_grid_cells" "${W}/sites.out" || { echo "FAIL: missing leak_grid_cells allocation site"; exit 1; }
grep -q "RANK-ASYMMETRIC LEAK? \[1\]" "${W}/sites.out" || { echo "FAIL: missing rank-asymmetric site flag"; exit 1; }

echo "=== 2. WI-081: --mem-threshold stops growing job before completion/OOM and emits leak digest"
./target/debug/mpidbg --agent --hang-timeout 15 --max-time 30 -o "${W}/oom" \
    run --heap --mem-threshold 160M -- ${L4} "${W}/heap_leak_sites" --grow > "${W}/oom.out" 2>&1 || true
cat "${W}/oom.out"
grep -q "MEM_THRESHOLD" "${W}/oom.out" || { echo "FAIL: missing MEM_THRESHOLD outcome"; exit 1; }
grep -q "MEMORY THRESHOLD CROSSED" "${W}/oom.out" || { echo "FAIL: missing MEMORY THRESHOLD CROSSED detail"; exit 1; }
grep -q "LEAK? rank 1:" "${W}/oom.out" || { echo "FAIL: missing leaking rank 1 in threshold digest"; exit 1; }
grep -q "leak_grid_cells" "${W}/oom.out" || { echo "FAIL: missing leak_grid_cells site in threshold digest"; exit 1; }

echo "=== 3. a site that holds more live blocks than the tracker's table can remember is not a leak once they are freed"
cat > "${W}/churn.dbg" <<'DBG'
break checkpoint_stop
continue
heap
heap sites
quit
DBG
./target/debug/mpidbg --batch -x "${W}/churn.dbg" run --heap -- ${L4} "${W}/heap_leak_sites" --churn > "${W}/churn.out" 2>&1
cat "${W}/churn.out"
# the report lists the sites with the most live bytes: once everything is freed the churn site has none, so it must
# be absent or show (almost) nothing live; with the old accounting it ratcheted up to megabytes on rank 1 and was
# flagged as a rank-asymmetric leak
if grep -E "churn_cell|churn_all" "${W}/churn.out" | grep -E "total live [0-9.]+ (MiB|GiB)" >/dev/null; then
    echo "FAIL: the freed churn site still shows live megabytes (live bytes counted although the live table was full)"; exit 1
fi
if grep -q "LEAK?" "${W}/churn.out"; then echo "FAIL: freed blocks reported as a leak"; exit 1; fi

echo "=== 4. WI-078: offline exit Memory Leak Report + CSV export on completed job"
./target/debug/mpidbg --agent --hang-timeout 15 --max-time 30 -o "${W}/leak_exit" \
    --leak-report-top-ranks 2 --leak-report-top-locations 5 --leak-report-top-call-paths 3 \
    --leak-report-csv "${W}/leaks.csv" \
    run --heap -- ${L4} "${W}/heap_leak_sites" > "${W}/leak_exit.out" 2>&1
cat "${W}/leak_exit.out"
grep -q "Memory Leak Report at Exit (4 finished rank(s))" "${W}/leak_exit.out" || { echo "FAIL: missing exit Memory Leak Report header"; exit 1; }
grep -q "Top leaking ranks (showing 2/4)" "${W}/leak_exit.out" || { echo "FAIL: --leak-report-top-ranks cap not applied"; exit 1; }
grep -q "leak_grid_cells" "${W}/leak_exit.out" || { echo "FAIL: missing symbolized leak_grid_cells at exit"; exit 1; }
grep -q "RANK-ASYMMETRIC LEAK? \[1\]" "${W}/leak_exit.out" || { echo "FAIL: missing rank-asymmetric leak flag at exit"; exit 1; }
grep -q "Top leaking call paths" "${W}/leak_exit.out" || { echo "FAIL: missing Top leaking call paths section"; exit 1; }
[ -s "${W}/leaks.csv" ] || { echo "FAIL: leaks.csv missing or empty"; exit 1; }
head -n 6 "${W}/leaks.csv"
grep -q "^rank,finished,rank_live_bytes," "${W}/leaks.csv" || { echo "FAIL: missing CSV header"; exit 1; }
grep -q "leak_grid_cells" "${W}/leaks.csv" || { echo "FAIL: missing leak_grid_cells row in leaks.csv"; exit 1; }

echo "=== Phase 8 Memory Debugging (WI-077 + WI-078 + WI-081) E2E PASSED ==="
