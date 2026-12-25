#!/usr/bin/env bash
# Regression tests for the PR 15 review of the Phase 8 heap tracker:
#   B1  more live blocks than the tracker's table can record must not crash a correct program (--heap-check)
#   B2  libc must not realloc/free a fenced block under attach-time injection or the static archive
#   B3  the shim must not write through a symlink planted at its report / `.maps` path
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

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-robust.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
${MPICC} -g -O0 -fno-omit-frame-pointer -Wall -Wextra -std=gnu11 \
    -o "${W}/app" tests/mpi_fixtures/heap_robustness.c

# Ranks that reached the end of their mode leave `$ROBUST_RESULT_DIR/<what>.rank<r>` (the digest has no rank stdout).
fresh() { rm -rf "${W}/res"; mkdir -p "${W}/res"; export ROBUST_RESULT_DIR="${W}/res"; }
marked() { ls "${W}/res" 2>/dev/null | grep -c "^$1\.rank" || true; }
completed() { grep -q 'Outcome:\*\* `completed`' "$1"; }

echo "=== B1. 200000 live blocks per rank under --heap-check (table holds ~115k): no crash, frees work"
for spec in fast thorough; do
    fresh
    ./target/debug/mpidbg --agent --hang-timeout 30 --max-time 90 -o "${W}/many_${spec}" \
        run --heap-check "${spec}" -- ${L2} "${W}/app" many 200000 > "${W}/many_${spec}.out" 2>&1 || true
    grep -E "Outcome|table is full|SIGSEGV|DOUBLE_FREE|INVALID_FREE" "${W}/many_${spec}.out" | head -5 || true
    completed "${W}/many_${spec}.out" || { echo "FAIL: --heap-check ${spec}: a correct program did not complete"; exit 1; }
    [ "$(marked many)" = "2" ] \
        || { echo "FAIL: both ranks must free 200000 blocks under --heap-check ${spec}"; exit 1; }
    if grep -qE "SIGSEGV|SIGABRT|HEAP CHECK ERROR" "${W}/many_${spec}.out"; then
        echo "FAIL: --heap-check ${spec} reported a fault in a correct program"; exit 1
    fi
done

echo "=== B2a. attach-time injection with a check spec: libc getline() reallocs an application block"
for spec in "" fast thorough; do
    cat > "${W}/a.dbg" <<DBG
break ready_for_attach
continue
heap enable ${spec}
break post_getline_done
continue
continue
quit
DBG
    fresh
    ./target/debug/mpidbg --batch -x "${W}/a.dbg" run -- ${L2} "${W}/app" getline > "${W}/attach_${spec:-plain}.out" 2>&1 || true
    tail -n 8 "${W}/attach_${spec:-plain}.out"
    [ "$(marked getline)" = "2" ] \
        || { echo "FAIL: getline crashed or hung after 'heap enable ${spec}'"; exit 1; }
    if grep -qE "SIGSEGV|SIGABRT" "${W}/attach_${spec:-plain}.out"; then
        echo "FAIL: 'heap enable ${spec}' crashed the program"; exit 1
    fi
done

echo "=== B2b. static archive (--wrap) with --heap-check: the same getline program"
LINK_FLAGS="$(./target/debug/mpidbg heap-link-flags)"
# shellcheck disable=SC2086
${MPICC} -g -O0 -fno-omit-frame-pointer tests/mpi_fixtures/heap_robustness.c ${LINK_FLAGS} -o "${W}/static_app"
fresh
MPIDBG_HEAP_NO_PRELOAD=1 ./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/static_gl" \
    run --heap-check fast -- ${L2} "${W}/static_app" getline > "${W}/static_gl.out" 2>&1 || true
grep -E "Outcome|SIGSEGV|HEAP CHECK ERROR" "${W}/static_gl.out" | head -5 || true
[ "$(marked getline)" = "2" ] \
    || { echo "FAIL: static archive: getline crashed under --heap-check"; exit 1; }

echo "=== B3a. a symlink planted at the heap-error report path is not written through"
V="${W}/victim_err"; echo "VICTIM-ERR" > "${V}"
fresh
./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/plant_err" \
    run --heap-check fast -- ${L1} "${W}/app" plant-heaperr "${V}" > "${W}/plant_err.out" 2>&1 || true
grep -E "Outcome|BUFFER_OVERFLOW" "${W}/plant_err.out" | head -3 || true
[ "$(cat "${V}")" = "VICTIM-ERR" ] || { echo "FAIL: shim wrote the heap-error report through a symlink"; cat "${V}"; exit 1; }
grep -q "BUFFER_OVERFLOW" "${W}/plant_err.out" || { echo "FAIL: the overflow was not reported"; exit 1; }

echo "=== B3b. a symlink planted at the exit-time .maps path is not written through"
V="${W}/victim_maps"; echo "VICTIM-MAPS" > "${V}"
fresh
./target/debug/mpidbg --agent --hang-timeout 20 --max-time 60 -o "${W}/plant_maps" \
    run --heap -- ${L1} "${W}/app" plant-maps "${V}" > "${W}/plant_maps.out" 2>&1 || true
grep -E "Outcome|Leak" "${W}/plant_maps.out" | head -3 || true
[ "$(marked plant-maps)" = "1" ] || { echo "FAIL: the plant-maps program did not finish"; exit 1; }
[ "$(cat "${V}")" = "VICTIM-MAPS" ] || { echo "FAIL: shim wrote the .maps snapshot through a symlink"; head -c 200 "${V}"; exit 1; }

echo "=== heap tracker robustness E2E PASSED ==="
