#!/usr/bin/env bash
# End-to-end verification for WI-085 (attach-time heap injection & static-link archive, no LD_PRELOAD).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

W="$(mktemp -d "${ROOT}/target/mpidbg-wi085.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "Open MPI|OpenRTE|prterun"; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
elif command -v mpirun >/dev/null 2>&1; then
    L4="mpirun -np 4"
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi

echo "=== 1. WI-085: attach-time heap tracking (heap enable, NO LD_PRELOAD)"
MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
${MPICC} -g -O0 -fno-omit-frame-pointer tests/mpi_fixtures/heap_attach_and_static.c -o "${W}/attach_app"
cat > "${W}/attach.dbg" <<'DBG'
break ready_for_attach
continue
heap enable
break post_attach_done
continue
heap
heap sites
quit
DBG
./target/debug/mpidbg --batch -x "${W}/attach.dbg" run -- ${L4} "${W}/attach_app" > "${W}/attach.out" 2>&1
cat "${W}/attach.out"
grep -q "injected libmpidbg_heap_tracker.so" "${W}/attach.out" || { echo "FAIL: heap enable did not inject tracker"; exit 1; }
grep -q "allocations made before attach are not tracked" "${W}/attach.out" || { echo "FAIL: missing pre-attach disclaimer"; exit 1; }
grep -q "post_attach_alloc" "${W}/attach.out" || { echo "FAIL: post_attach_alloc not tracked after heap enable"; exit 1; }
grep -q "RANK-ASYMMETRIC LEAK? \[1\]" "${W}/attach.out" || { echo "FAIL: rank 1 post-attach leak not flagged"; exit 1; }

echo "=== 2. WI-085: static-link archive (libmpidbg_heap_tracker_static.a + mpidbg heap-link-flags, NO LD_PRELOAD)"
LINK_FLAGS="$(./target/debug/mpidbg heap-link-flags)"
echo "heap-link-flags: ${LINK_FLAGS}"
# shellcheck disable=SC2086
${MPICC} -g -O0 -fno-omit-frame-pointer tests/mpi_fixtures/heap_attach_and_static.c ${LINK_FLAGS} -o "${W}/static_wrap_app"
MPIDBG_HEAP_NO_PRELOAD=1 ./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/static_rep" \
    run --heap -- ${L4} "${W}/static_wrap_app" > "${W}/static.out" 2>&1
cat "${W}/static.out"
grep -q "post_attach_alloc" "${W}/static.out" || { echo "FAIL: static-linked heap tracker missed post_attach_alloc"; exit 1; }
grep -q "RANK-ASYMMETRIC LEAK? \[1\]" "${W}/static.out" || { echo "FAIL: static-linked heap tracker missed rank 1 leak"; exit 1; }

echo "=== WI-085 (attach-time + static-link heap tracking) E2E PASSED ==="
