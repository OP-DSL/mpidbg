#!/usr/bin/env bash
# End-to-end verification for WI-063: C++ exception-unwinding awareness in stacks and digest.
# Verifies that when one rank throws an exception and unwinds through an RAII destructor calling
# MPI_Barrier while peers enter MPI_Allreduce, the digest names the throw site, names the
# destructor, and marks unwinding frames with `[unwinding]`.
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

CXX_MPI=""
for cand in "${MPICXX:-}" CC mpicxx mpic++; do
    [ -n "${cand}" ] || continue
    if command -v "${cand}" >/dev/null 2>&1; then
        CXX_MPI="${cand}"
        break
    fi
done
if [ -z "${CXX_MPI}" ]; then
    echo "SKIP: no MPI C++ compiler found"
    exit 0
fi

if command -v mpirun >/dev/null 2>&1; then
    if mpirun --version 2>&1 | grep -qiE "Open MPI|OpenRTE|prterun"; then
        L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
    else
        L4="mpirun -np 4"
    fi
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-cpp-unwind.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

"${CXX_MPI}" -g -O1 -std=c++17 -Wall -Wextra \
    -o "${W}/cpp_unwind_deadlock" tests/mpi_fixtures/cpp_unwind_deadlock.cpp

echo "=== WI-063: C++ exception unwinding through ~ScopedCollectiveGuard -> MPI_Barrier"
./target/debug/mpidbg --offline --agent --hang-timeout 4 --max-time 20 -o "${W}/unwind" \
    run --msgq -- ${L4} "${W}/cpp_unwind_deadlock" > "${W}/digest.md" 2>&1 || true
cat "${W}/digest.md"

grep -q "suspected_deadlock" "${W}/digest.md" || { echo "FAIL: missing suspected_deadlock outcome"; exit 1; }
grep -q "validate_local_cell" "${W}/digest.md" || { echo "FAIL: missing throw site validate_local_cell"; exit 1; }
grep -q "~ScopedCollectiveGuard" "${W}/digest.md" || { echo "FAIL: missing destructor ~ScopedCollectiveGuard"; exit 1; }
grep -q "\[unwinding\]" "${W}/digest.md" || { echo "FAIL: missing [unwinding] stack annotation"; exit 1; }

echo "=== WI-063 C++ Exception Unwinding E2E PASSED ==="
