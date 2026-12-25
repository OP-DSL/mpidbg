#!/usr/bin/env bash
# End-to-end verification script for WI-005 on `cl` (builds binaries, verifies ldd, runs live launch & attach).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
echo "=== Checking shared library dependencies (mpidbg & mpidbg-daemon) ==="
ldd target/debug/mpidbg
ldd target/debug/mpidbg-daemon

cargo test -p mpidbg-coord --test launch_and_attach_live -- --nocapture
