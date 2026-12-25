#!/usr/bin/env bash
# End-to-end verification for WI-083 (custom allocators, mmap/munmap, C++ new/delete, Fortran ALLOCATE).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

W="$(mktemp -d "${ROOT}/target/mpidbg-wi083.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "Open MPI|OpenRTE|prterun"; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
elif command -v mpirun >/dev/null 2>&1; then
    L4="mpirun -np 4"
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi

MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
MPICXX="${MPICXX:-$([ -n "${CRAYPE_VERSION:-}" ] && echo CC || echo mpicxx)}"
MPIFC="${MPIFC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo ftn || echo mpifort)}"
FFLAGS="$( [ "${PE_ENV:-}" = "CRAY" ] && echo "-g -O0" || echo "-g -O0 -fno-omit-frame-pointer" )"

echo "=== 1. WI-083: custom allocator (--heap-custom-alloc) + anonymous mmap/munmap (C)"
${MPICC} -g -O0 -fno-omit-frame-pointer tests/mpi_fixtures/heap_custom_and_mmap.c -o "${W}/custom_mmap"
./target/debug/mpidbg --agent --heap-custom-alloc my_arena_alloc --hang-timeout 10 --max-time 25 -o "${W}/cm" \
    run --heap -- ${L4} "${W}/custom_mmap" > "${W}/cm.out" 2>&1
cat "${W}/cm.out"
grep -q "alloc_mesh_state" "${W}/cm.out" || { echo "FAIL: custom allocator did not attribute to alloc_mesh_state"; exit 1; }
grep -q "alloc_halo_cache" "${W}/cm.out" || { echo "FAIL: custom allocator did not attribute to alloc_halo_cache"; exit 1; }
grep -q "alloc_mmap_region" "${W}/cm.out" || { echo "FAIL: anonymous mmap leak not attributed to alloc_mmap_region"; exit 1; }
if grep -q "my_arena_alloc" "${W}/cm.out"; then
    echo "FAIL: custom allocator wrapper my_arena_alloc should be hidden in favor of callers"; exit 1
fi

echo "=== 2. WI-083: C++ operator new[] / delete[] and std::vector"
${MPICXX} -g -O0 -fno-omit-frame-pointer tests/mpi_fixtures/heap_cpp_new.cpp -o "${W}/cpp_new"
./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/cpp" \
    run --heap -- ${L4} "${W}/cpp_new" > "${W}/cpp.out" 2>&1
cat "${W}/cpp.out"
grep -q "cpp_alloc_step" "${W}/cpp.out" || { echo "FAIL: C++ new/vector leak not attributed to cpp_alloc_step"; exit 1; }
grep -q "RANK-ASYMMETRIC LEAK? \[1\]" "${W}/cpp.out" || { echo "FAIL: rank 1 C++ new[] leak not flagged"; exit 1; }

if command -v "${MPIFC}" >/dev/null 2>&1; then
    echo "=== 3. WI-083: Fortran ALLOCATE / DEALLOCATE"
    # shellcheck disable=SC2086
    ${MPIFC} ${FFLAGS} tests/mpi_fixtures/heap_fortran_alloc.f90 -o "${W}/f_alloc"
    ./target/debug/mpidbg --agent --hang-timeout 10 --max-time 25 -o "${W}/fort" \
        run --heap -- ${L4} "${W}/f_alloc" > "${W}/fort.out" 2>&1
    cat "${W}/fort.out"
    if [ "${PE_ENV:-}" = "CRAY" ]; then
        # Cray Fortran's libfi.so (`__ALLOCATE`) is built without frame pointers, so the unwind
        # stops at `__ALLOCATE` while still catching the rank-2 asymmetric Fortran leak.
        grep -qiE "fortran_alloc_grid|__ALLOCATE" "${W}/fort.out" || { echo "FAIL: Fortran ALLOCATE leak not attributed"; exit 1; }
    else
        grep -qi "fortran_alloc_grid" "${W}/fort.out" || { echo "FAIL: Fortran ALLOCATE leak not attributed to fortran_alloc_grid"; exit 1; }
    fi
    grep -q "RANK-ASYMMETRIC LEAK? \[2\]" "${W}/fort.out" || { echo "FAIL: rank 2 Fortran ALLOCATE leak not flagged"; exit 1; }
else
    echo "=== 3. SKIP Fortran test (mpifort not available)"
fi

echo "=== WI-083 (custom allocators, mmap/munmap, C++/Fortran) E2E PASSED ==="
