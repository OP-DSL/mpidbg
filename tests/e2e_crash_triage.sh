#!/usr/bin/env bash
# End-to-end verification script for WI-007 (Abnormal Termination Signal Triage & Core-Storm Prevention).
set -euo pipefail

# If invoked via `srun -N 2 -n 8 ./tests/e2e_crash_triage.sh`, run test driver only on task 0!
if [ "${SLURM_PROCID:-0}" != "0" ]; then
    exit 0
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
ls -lh target/debug/libmpidbg_crash_guard.so
cargo test -p mpidbg-coord --test crash_triage_live -- --nocapture
