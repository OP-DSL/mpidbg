#!/usr/bin/env bash
# End-to-end verification for WI-087: installing mpidbg into a read-only (chmod 555)
# HPC module-style prefix (`<prefix>/bin/` + `<prefix>/lib/mpidbg/`) and running
# `--agent run --msgq --heap` without writing anything inside the install prefix.
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-ro-install.XXXXXX")"
cleanup() {
    chmod -R u+w "${W}/prefix" 2>/dev/null || true
    # on NFS a binary that is still executing (the node daemon exits a moment after the job) is removed as a
    # `.nfsXXXX` file and the directory is "not empty" for a second: retry instead of failing a passed test
    [ "${KEEP:-0}" = 1 ] || rm -rf "${W}" 2>/dev/null || { sleep 3; rm -rf "${W}" 2>/dev/null || true; }
}
trap cleanup EXIT

./scripts/install.sh "${W}/prefix" debug
# Make the entire installed prefix strictly read-only (simulating /opt/software module dir).
chmod -R a-w "${W}/prefix"

if command -v mpirun >/dev/null 2>&1; then
    LAUNCH2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
else
    LAUNCH2="srun --overlap --overcommit --cpu-bind=none -N 1 -n 2"
fi

CACHE="${W}/user-cache"
mkdir -p "${CACHE}"

echo "=== 1. Crash triage from read-only prefix (verifies lib/mpidbg/libmpidbg_crash_guard.so lookup)"
MPIDBG_CACHE_DIR="${CACHE}" timeout 90 "${W}/prefix/bin/mpidbg" --offline --agent \
    -o "${W}/crash" run --heap -- ${LAUNCH2} ./tests/mpi_fixtures/bin/rank_segfault 1 \
    > "${W}/crash.out" 2>&1
cat "${W}/crash.out"
grep -Fq "SIGSEGV" "${W}/crash.out"
grep -Fq "rank_segfault.c" "${W}/crash.out"
! grep -Fq "crash_guard.so not found" "${W}/crash.out"

echo "=== 2. Deadlock triage with --msgq from read-only prefix (verifies MPIDBG_CACHE_DIR)"
MPIDBG_CACHE_DIR="${CACHE}" timeout 90 "${W}/prefix/bin/mpidbg" --offline --agent \
    --hang-timeout 4 -o "${W}/deadlock" run --msgq -- ${LAUNCH2} ./tests/mpi_fixtures/bin/deadlock_p2p --pair --timeout 30 \
    > "${W}/deadlock.out" 2>&1
cat "${W}/deadlock.out"
grep -Fq "cycle #1" "${W}/deadlock.out"
test -n "$(find "${CACHE}/msgq" -name 'libmpidbg_msgq_tracker-*.so' -print -quit)"

echo "=== WI-087 Read-only HPC prefix install E2E PASSED ==="
