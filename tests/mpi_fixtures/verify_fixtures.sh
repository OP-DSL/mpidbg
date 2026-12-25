#!/usr/bin/env bash
# verify_fixtures.sh — Verify all 6 C, Fortran, and CUDA MPI fixtures via Slurm on `cl`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

module load gnu12/12.3.0 openmpi/5.0.11 gpu/cuda/12.3
make all

echo "[1/6] Testing C MPI ring across 2 CPU nodes (8 ranks)..."
srun --partition=cpu -N 2 -n 8 -t 00:02:00 ./bin/ring_c 5

echo "[2/6] Testing Fortran 90 module + allocatable halo array across 2 CPU nodes (8 ranks)..."
srun --partition=cpu -N 2 -n 8 -t 00:02:00 ./bin/halo_fortran

echo "[3/6] Testing single-rank NaN/outlier generator across 2 CPU nodes (8 ranks)..."
srun --partition=cpu -N 2 -n 8 -t 00:02:00 ./bin/rank_outlier

echo "[4/6] Testing deterministic deadlock self-timeout (2s alarm) on CPU node..."
set +e
srun --partition=cpu -N 1 -n 4 -t 00:02:00 ./bin/deadlock_p2p --timeout 2
rc_deadlock=$?
set -e
if [ "${rc_deadlock}" -eq 0 ]; then
    echo "ERROR: deadlock_p2p unexpectedly exited 0!" >&2
    exit 1
fi
echo "  -> deadlock_p2p stalled and self-timed-out as expected (rc=${rc_deadlock})."

echo "[5/6] Testing single-rank SIGSEGV fixture (ulimit -c 0) on CPU node..."
set +e
srun --partition=cpu -N 1 -n 4 -t 00:02:00 bash -c 'ulimit -c 0; exec ./bin/rank_segfault'
rc_segv=$?
set -e
if [ "${rc_segv}" -eq 0 ]; then
    echo "ERROR: rank_segfault unexpectedly exited 0!" >&2
    exit 1
fi
echo "  -> rank_segfault faulted on target rank as expected (rc=${rc_segv})."

echo "[6/6] Testing CUDA + MPI vector kernel on GPU node (2 ranks, 1 GPU)..."
srun --partition=gpu -N 1 -n 2 --gpus=1 -t 00:02:00 ./bin/vecadd_cuda_mpi

echo "ALL 6 MPI FIXTURES VERIFIED SUCCESSFULLY ON SLURM!"
