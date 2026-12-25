#!/usr/bin/env bash
# End-to-end verification for WI-079 (--heap-check without rebuild) and WI-080 (ptrinfo).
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

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-hc-ptr.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
${MPICC} -g -O0 -fno-omit-frame-pointer -Wall -Wextra -std=c11 \
    -o "${W}/heap_err" tests/mpi_fixtures/heap_errors_and_ptrinfo.c

echo "=== 1. WI-079 (--heap-check fast): fencepost BUFFER_OVERFLOW on rank 1 with alloc stack"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/ovf" \
    run --heap-check fast -- ${L4} "${W}/heap_err" --overflow > "${W}/ovf.out" 2>&1 || true
cat "${W}/ovf.out"
grep -q "BUFFER_OVERFLOW" "${W}/ovf.out" || { echo "FAIL: missing BUFFER_OVERFLOW"; exit 1; }
grep -q "alloc_stencil_buf" "${W}/ovf.out" || { echo "FAIL: missing alloc_stencil_buf alloc stack"; exit 1; }

echo "=== 2. WI-079 (--heap-check fast): DOUBLE_FREE on rank 2 with alloc & free stacks"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/df" \
    run --heap-check fast -- ${L4} "${W}/heap_err" --double-free > "${W}/df.out" 2>&1 || true
cat "${W}/df.out"
grep -q "DOUBLE_FREE" "${W}/df.out" || { echo "FAIL: missing DOUBLE_FREE"; exit 1; }
grep -q "alloc_stencil_buf" "${W}/df.out" || { echo "FAIL: missing alloc stack on DOUBLE_FREE"; exit 1; }
grep -q "release_stencil_buf" "${W}/df.out" || { echo "FAIL: missing free stack on DOUBLE_FREE"; exit 1; }

echo "=== 3. WI-079 (--heap-check balanced,interval=4): USE_AFTER_FREE_WRITE on rank 1"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/uaf" \
    run --heap-check balanced,interval=4 -- ${L4} "${W}/heap_err" --uaf-write > "${W}/uaf.out" 2>&1 || true
cat "${W}/uaf.out"
grep -q "USE_AFTER_FREE_WRITE" "${W}/uaf.out" || { echo "FAIL: missing USE_AFTER_FREE_WRITE"; exit 1; }
grep -q "alloc_stencil_buf" "${W}/uaf.out" || { echo "FAIL: missing alloc stack on UAF"; exit 1; }
grep -q "release_stencil_buf" "${W}/uaf.out" || { echo "FAIL: missing free stack on UAF"; exit 1; }

echo "=== 4. WI-079 (--heap-check thorough): hardware GUARD_PAGE_OVERFLOW on rank 3"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/govf" \
    run --heap-check thorough -- ${L4} "${W}/heap_err" --guard-overflow > "${W}/govf.out" 2>&1 || true
cat "${W}/govf.out"
grep -q "GUARD_PAGE_OVERFLOW" "${W}/govf.out" || { echo "FAIL: missing GUARD_PAGE_OVERFLOW"; exit 1; }
grep -q "alloc_stencil_buf" "${W}/govf.out" || { echo "FAIL: missing alloc stack on GUARD_PAGE_OVERFLOW"; exit 1; }

echo "=== 5. WI-079 (--heap-check guard-before): hardware GUARD_PAGE_UNDERFLOW on rank 3"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/gudf" \
    run --heap-check guard-before -- ${L4} "${W}/heap_err" --guard-underflow > "${W}/gudf.out" 2>&1 || true
cat "${W}/gudf.out"
grep -q "GUARD_PAGE_UNDERFLOW" "${W}/gudf.out" || { echo "FAIL: missing GUARD_PAGE_UNDERFLOW"; exit 1; }
grep -q "alloc_stencil_buf" "${W}/gudf.out" || { echo "FAIL: missing alloc stack on GUARD_PAGE_UNDERFLOW"; exit 1; }

echo "=== 6. WI-079 (--heap-check thorough): hardware FREE_PROTECT_UAF on rank 2"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/fp" \
    run --heap-check thorough -- ${L4} "${W}/heap_err" --free-protect > "${W}/fp.out" 2>&1 || true
cat "${W}/fp.out"
grep -q "FREE_PROTECT_UAF" "${W}/fp.out" || { echo "FAIL: missing FREE_PROTECT_UAF"; exit 1; }
grep -q "release_stencil_buf" "${W}/fp.out" || { echo "FAIL: missing free stack on FREE_PROTECT_UAF"; exit 1; }

echo "=== 7. WI-080 (ptrinfo): cross-rank pointer classification & dangling detection"
cat > "${W}/ptr.dbg" <<'DBG'
break inspect_pointers
continue
ptrinfo p_buf
ptrinfo p_null
ptrinfo p_stack
ptrinfo p_global
ptrinfo p_fence
quit
DBG
./target/debug/mpidbg --batch -x "${W}/ptr.dbg" run --heap-check fast -- ${L4} "${W}/heap_err" --ptrinfo > "${W}/ptr.out" 2>&1
cat "${W}/ptr.out"
python3 - "${W}/ptr.out" <<'PY'
import re, sys
txt = open(sys.argv[1]).read()
def body(expr):
    marker = f"=== Pointer Info: `{expr}`"
    i = txt.find(marker)
    assert i >= 0, f"missing Pointer Info section for {expr}"
    # Skip header line itself so assertions only inspect the classification body (`WI-106`).
    nl = txt.find("\n", i)
    assert nl >= 0
    rest = txt[nl + 1:]
    ends = [p for p in (rest.find("=== Pointer Info:"), rest.find("\n+ ")) if p >= 0]
    return rest[:min(ends)] if ends else rest

b_buf = body("p_buf")
assert re.search(r"DANGLING POINTER!.*\[3\]", b_buf), f"missing dangling pointer flag on rank 3:\n{b_buf}"
assert "CROSS-RANK POINTER MISMATCH" in b_buf, f"missing cross-rank mismatch:\n{b_buf}"
assert re.search(r"\[0-2\]:\s*live heap\b", b_buf), f"missing [0-2] live heap body line:\n{b_buf}"
assert re.search(r"\[3\]:\s*freed heap\b", b_buf), f"missing [3] freed heap body line:\n{b_buf}"

b_null = body("p_null")
assert re.search(r"\[0-3\]:\s*null\b", b_null), f"missing [0-3] null body line:\n{b_null}"

b_stack = body("p_stack")
assert re.search(r"\[0-3\]:\s*stack\b", b_stack), f"missing [0-3] stack body line:\n{b_stack}"

b_global = body("p_global")
assert re.search(r"\[0-3\]:\s*global\b", b_global), f"missing [0-3] global body line:\n{b_global}"

b_fence = body("p_fence")
assert re.search(r"\[0-2\]:\s*fencepost\b", b_fence), f"missing [0-2] fencepost body line:\n{b_fence}"
print("OK: all 5 ptrinfo body sections verified")
PY

echo "=== 8. WI-084 (--heap-suppress): suppress DOUBLE_FREE via file so job completes cleanly"
cat > "${W}/heap.supp" <<'SUPP'
# Suppress known double-free in release_stencil_buf and intentional cache leak in alloc_expected_cache
DOUBLE_FREE:func:release_stencil_buf
LEAK:alloc:alloc_expected_cache
SUPP
./target/debug/mpidbg --agent --heap-suppress "${W}/heap.supp" --hang-timeout 10 --max-time 25 -o "${W}/supp" \
    run --heap-check fast -- ${L4} "${W}/heap_err" --double-free > "${W}/supp.out" 2>&1
cat "${W}/supp.out"
grep -qE "Outcome:.*completed" "${W}/supp.out" || { echo "FAIL: suppressed DOUBLE_FREE did not complete cleanly"; exit 1; }
grep -q "Suppressed runtime heap-check error(s): 1" "${W}/supp.out" || { echo "FAIL: missing suppressed runtime heap-check count"; exit 1; }
grep -q "Suppressed:.*leak site record(s)" "${W}/supp.out" || { echo "FAIL: missing suppressed leak site summary"; exit 1; }
if grep -q "HEAP CHECK ERROR (DOUBLE_FREE)" "${W}/supp.out"; then
    echo "FAIL: suppressed DOUBLE_FREE leaked into digest"; exit 1
fi
if grep -q "alloc_expected_cache" "${W}/supp.out"; then
    echo "FAIL: suppressed alloc_expected_cache leak leaked into digest"; exit 1
fi

echo "=== WI-079 (--heap-check) + WI-080 (ptrinfo) + WI-084 (--heap-suppress) E2E PASSED ==="
