#!/usr/bin/env bash
# Regression E2E suite for Phase 8 review bugs:
#   BUG-023: quarantine byte cap on 2 MiB churn + single report per uncorrected overflow
#   BUG-024: OMPI_MCA_memory / UCX_MEM_MMAP_HOOK_MODE not forced when MPIDBG_HEAP_TRACK_MMAP=0
#   BUG-025: SIZE_MAX / padded-size overflow -> NULL+ENOMEM, forked child free/realloc under MALLOC_CHECK_=3
#   BUG-026: MPIDBG_HEAP_SUPPRESS with `;` separator (preserving `:` in rules), invalid REPL flags & bare `add` error
#   BUG-027: ptrinfo on large BSS array, OpenMP worker stack (not `mapped file`), and rank stopped inside MPI_Barrier
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "Open MPI|OpenRTE|prterun"; then
    L2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
    L1="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 1"
elif command -v mpirun >/dev/null 2>&1; then
    L2="mpirun -np 2"
    L1="mpirun -np 1"
else
    L2="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 2"
    L1="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 1"
fi

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-bugfixes.XXXXXX")"
trap 'rm -rf "${W}" 2>/dev/null || true' EXIT

MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
${MPICC} -g -O0 -fno-omit-frame-pointer -fopenmp -Wall -Wextra -std=gnu11 \
    -o "${W}/bugapp" tests/mpi_fixtures/heap_phase8_bugs.c

fresh() { rm -rf "${W}/res"; mkdir -p "${W}/res"; export BUGFIX_RESULT_DIR="${W}/res"; }
marked() { ls "${W}/res" 2>/dev/null | grep -c "^$1\.rank" || true; }

echo "=== 1. BUG-023a: 2 MiB free churn under --heap-check balanced stays within quarantine cap"
fresh
./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/quar" \
    run --heap-check balanced -- ${L1} "${W}/bugapp" quar > "${W}/quar.out" 2>&1 || true
grep -E "Outcome|quarantine|SIGSEGV" "${W}/quar.out" | head -5 || true
grep -q 'Outcome:\*\* `completed`' "${W}/quar.out" || { echo "FAIL: quar did not complete"; cat "${W}/quar.out"; exit 1; }
[ "$(marked quar)" = "1" ] || { echo "FAIL: quar RSS cap check failed"; cat "${W}/quar.out"; exit 1; }

echo "=== 2. BUG-023b: one uncorrected overflow + 1000 ops produces exactly 1 suppressed report"
fresh
./target/debug/mpidbg --agent --heap-suppress 'BUFFER_OVERFLOW:func:*' --hang-timeout 20 --max-time 60 -o "${W}/persist" \
    run --heap-check balanced,interval=4 -- ${L2} "${W}/bugapp" persist > "${W}/persist.out" 2>&1 || true
grep -E "Outcome|Suppressed runtime" "${W}/persist.out" | head -5 || true
grep -q 'Outcome:\*\* `completed`' "${W}/persist.out" || { echo "FAIL: persist did not complete"; cat "${W}/persist.out"; exit 1; }
grep -q "Suppressed runtime heap-check error(s): 1" "${W}/persist.out" \
    || { echo "FAIL: expected exactly 1 suppressed runtime report for 1 overflow"; cat "${W}/persist.out"; exit 1; }
[ "$(marked persist)" = "2" ] || { echo "FAIL: persist ranks did not finish"; exit 1; }

echo "=== 3. BUG-025a: SIZE_MAX / padded-size overflow -> NULL + ENOMEM across fast/balanced/thorough"
for spec in fast balanced thorough; do
    fresh
    ./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/huge_${spec}" \
        run --heap-check "${spec}" -- ${L1} "${W}/bugapp" huge > "${W}/huge_${spec}.out" 2>&1 || true
    grep -q 'Outcome:\*\* `completed`' "${W}/huge_${spec}.out" \
        || { echo "FAIL: huge failed under ${spec}"; cat "${W}/huge_${spec}.out"; exit 1; }
    [ "$(marked huge)" = "1" ] || { echo "FAIL: huge assertions failed under ${spec}"; exit 1; }
done

echo "=== 4. BUG-025b: forked child frees/reallocs parent fenced & guarded blocks under MALLOC_CHECK_=3"
for spec in fast thorough; do
    fresh
    MALLOC_CHECK_=3 ./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/fork_${spec}" \
        run --heap-check "${spec}" -- ${L1} "${W}/bugapp" forkfree > "${W}/fork_${spec}.out" 2>&1 || true
    grep -q 'Outcome:\*\* `completed`' "${W}/fork_${spec}.out" \
        || { echo "FAIL: forkfree failed under ${spec}"; cat "${W}/fork_${spec}.out"; exit 1; }
    [ "$(marked forkfree)" = "1" ] || { echo "FAIL: forkfree child failed under ${spec}"; exit 1; }
done

echo "=== 5. BUG-026: MPIDBG_HEAP_SUPPRESS with colons + REPL invalid flag & bare add errors"
fresh
MPIDBG_HEAP_SUPPRESS='DOUBLE_FREE:func:release_env_df; LEAK:alloc:alloc_env_leaked' \
    ./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/envsupp" \
    run --heap-check fast -- ${L2} "${W}/bugapp" envsupp > "${W}/envsupp.out" 2>&1 || true
cat "${W}/envsupp.out"
grep -q 'Outcome:\*\* `completed`' "${W}/envsupp.out" || { echo "FAIL: MPIDBG_HEAP_SUPPRESS did not suppress DOUBLE_FREE"; exit 1; }
grep -q "Suppressed runtime heap-check error(s): 1" "${W}/envsupp.out" || { echo "FAIL: missing suppressed DOUBLE_FREE count"; exit 1; }
grep -q "suppressed excluded" "${W}/envsupp.out" || { echo "FAIL: suppressed bytes not excluded in headline"; exit 1; }
if grep -q "alloc_env_leaked" "${W}/envsupp.out"; then
    echo "FAIL: alloc_env_leaked leaked into digest despite MPIDBG_HEAP_SUPPRESS"; exit 1
fi

cat > "${W}/repl_err.dbg" <<DBG
run --heap-check thorogh -- ${L1} ${W}/bugapp envcheck
quit
DBG
./target/debug/mpidbg --batch -x "${W}/repl_err.dbg" > "${W}/repl_err.out" 2>&1 || true
grep -qi "unknown\|error" "${W}/repl_err.out" || { echo "FAIL: invalid --heap-check in REPL was silently accepted"; cat "${W}/repl_err.out"; exit 1; }

cat > "${W}/bare_add.dbg" <<'DBG'
heap suppress add
quit
DBG
./target/debug/mpidbg --batch -x "${W}/bare_add.dbg" run --heap -- ${L1} "${W}/bugapp" envcheck > "${W}/bare_add.out" 2>&1 || true
grep -qi "Usage: heap suppress add" "${W}/bare_add.out" || { echo "FAIL: bare 'heap suppress add' did not return usage error"; cat "${W}/bare_add.out"; exit 1; }

echo "=== 6. BUG-024: MPIDBG_HEAP_TRACK_MMAP=0 leaves OMPI_MCA_memory & UCX_MEM_MMAP_HOOK_MODE unset"
fresh
MPIDBG_HEAP_TRACK_MMAP=0 ./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/envchk" \
    run --heap -- ${L1} "${W}/bugapp" envcheck > "${W}/envchk.out" 2>&1 || true
grep -q 'Outcome:\*\* `completed`' "${W}/envchk.out" || { echo "FAIL: envcheck failed with TRACK_MMAP=0"; cat "${W}/envchk.out"; exit 1; }
[ "$(marked envcheck)" = "1" ] || { echo "FAIL: OMPI/UCX patcher vars were still set with TRACK_MMAP=0"; exit 1; }

echo "=== 7. BUG-027: ptrinfo on large BSS array, OpenMP worker stack, and rank stopped inside MPI_Barrier"
cat > "${W}/ptr_ext.dbg" <<'DBG'
break inspect_ext_ptrs
continue
ptrinfo p_bss
ptrinfo p_omp_stack
break hold_in_barrier
continue
continue
quit
DBG
fresh
./target/debug/mpidbg --batch -x "${W}/ptr_ext.dbg" run --heap-check fast -- ${L2} "${W}/bugapp" ptrinfo-ext > "${W}/ptr_ext.out" 2>&1
cat "${W}/ptr_ext.out"
# Extract the per-section outputs to ensure neither BSS nor OpenMP stack is labeled `mapped file`.
python3 - "${W}/ptr_ext.out" <<'PY'
import sys
txt = open(sys.argv[1]).read()
def section(expr):
    marker = f"=== Pointer Info: `{expr}`"
    i = txt.find(marker)
    assert i >= 0, f"missing section for {expr}"
    j = txt.find("=== Pointer Info:", i + len(marker))
    k = txt.find("\n+ ", i + len(marker))
    ends = [x for x in (j, k) if x > 0]
    return txt[i:min(ends)] if ends else txt[i:]

s_bss = section("p_bss")
assert "mapped file" not in s_bss, f"BSS mislabeled as mapped file:\n{s_bss}"
assert ("global" in s_bss or "anonymous" in s_bss), f"unexpected BSS classification:\n{s_bss}"

s_omp = section("p_omp_stack")
assert "mapped file" not in s_omp, f"OpenMP worker stack mislabeled as mapped file:\n{s_omp}"
assert ("anonymous" in s_omp or "stack" in s_omp), f"unexpected OpenMP stack classification:\n{s_omp}"
print("OK: BSS and OpenMP worker stack classified accurately")
PY

# Also verify ptrinfo on a rank parked inside MPI_Barrier (frame selection from system leaf -> user frame):
cat > "${W}/ptr_mpi.dbg" <<'DBG'
break heap_phase8_bugs.c:77
continue
interrupt
ptrinfo p_local_buf
quit
DBG
./target/debug/mpidbg --batch -x "${W}/ptr_mpi.dbg" run --heap-check fast -- ${L2} "${W}/bugapp" ptrinfo-ext > "${W}/ptr_mpi.out" 2>&1
cat "${W}/ptr_mpi.out"
grep -q "live heap" "${W}/ptr_mpi.out" || { echo "FAIL: ptrinfo failed on rank stopped inside MPI_Barrier"; exit 1; }
if grep -q "No symbol" "${W}/ptr_mpi.out"; then
    echo "FAIL: ptrinfo hit 'No symbol' on rank stopped inside MPI_Barrier"; exit 1
fi

echo "=== 8. WI-106: multithreaded OpenMP malloc/realloc/free churn under --heap-check balanced"
fresh
./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/threads" \
    run --heap-check balanced -- ${L2} "${W}/bugapp" threads > "${W}/threads.out" 2>&1 || true
grep -E "Outcome|HEAP CHECK ERROR|SIGSEGV" "${W}/threads.out" | head -5 || true
grep -q 'Outcome:\*\* `completed`' "${W}/threads.out" || { echo "FAIL: multithreaded balanced run did not complete"; cat "${W}/threads.out"; exit 1; }
[ "$(marked threads)" = "2" ] || { echo "FAIL: multithreaded ranks did not finish"; exit 1; }
if grep -qE "HEAP CHECK ERROR|SIGSEGV|SIGABRT" "${W}/threads.out"; then
    echo "FAIL: false positive or crash in multithreaded run"; cat "${W}/threads.out"; exit 1
fi

echo "=== 9. WI-106: attach-time heap enable with check spec (heap enable fast) catches overflow"
cat > "${W}/att_chk.dbg" <<'DBG'
break ready_for_attach_check
continue
heap enable fast
continue
quit
DBG
./target/debug/mpidbg --batch -x "${W}/att_chk.dbg" run -- ${L2} "${W}/bugapp" attach-check > "${W}/att_chk.out" 2>&1 || true
cat "${W}/att_chk.out"
grep -q "injected libmpidbg_heap_tracker.so" "${W}/att_chk.out" || { echo "FAIL: heap enable fast did not inject"; exit 1; }
grep -q "BUFFER_OVERFLOW" "${W}/att_chk.out" || { echo "FAIL: attach-time heap enable fast did not catch post-attach overflow"; exit 1; }

echo "=== 10. WI-105: scripts/install.sh installs static archive and installed mpidbg heap-link-flags works"
./scripts/install.sh "${W}/prefix" debug
test -f "${W}/prefix/lib/mpidbg/libmpidbg_heap_tracker_static.a" \
    || { echo "FAIL: install.sh did not install libmpidbg_heap_tracker_static.a"; exit 1; }
INST_FLAGS="$("${W}/prefix/bin/mpidbg" heap-link-flags)"
echo "installed heap-link-flags: ${INST_FLAGS}"
echo "${INST_FLAGS}" | grep -q "${W}/prefix/lib/mpidbg/libmpidbg_heap_tracker_static.a" \
    || { echo "FAIL: installed heap-link-flags did not point to installed static archive"; exit 1; }
# shellcheck disable=SC2086
${MPICC} -g -O0 -fno-omit-frame-pointer tests/mpi_fixtures/heap_attach_and_static.c ${INST_FLAGS} -o "${W}/inst_static_app"
"${W}/prefix/bin/mpidbg" --agent --hang-timeout 15 --max-time 45 -o "${W}/inst_static" \
    run --heap -- ${L2} "${W}/inst_static_app" > "${W}/inst_static.out" 2>&1
grep -q "Memory Leak Report at Exit" "${W}/inst_static.out" || { echo "FAIL: installed static archive binary did not emit exit leak report"; cat "${W}/inst_static.out"; exit 1; }
grep -q "post_attach_alloc" "${W}/inst_static.out" || { echo "FAIL: installed static archive binary missing site attribution"; cat "${W}/inst_static.out"; exit 1; }

echo "=== Phase 8 bugfix regressions (BUG-023..BUG-027 + WI-105 + WI-106) E2E PASSED ==="
