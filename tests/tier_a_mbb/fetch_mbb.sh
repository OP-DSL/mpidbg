#!/usr/bin/env bash
# Fetch the full Tier-A suites into a cache directory (idempotent). Needs network; the curated set does not.
#   tests/tier_a_mbb/fetch_mbb.sh [CACHE_DIR]        (default /tmp/mpidbg-mbb-cache)
# Then:  tests/tier_a_mbb/run_tier_a.py --corpus CACHE_DIR/mbb-code-coverage/testcodes
# Set MBB_COVERAGE_REF / MBB_BUGBENCH_REF to pin a commit (recommended for published numbers).
set -euo pipefail
CACHE="${1:-/tmp/mpidbg-mbb-cache}"
mkdir -p "$CACHE"
fetch() { # name url ref
    local dir="$CACHE/$1"
    if [ ! -d "$dir/.git" ]; then git clone --quiet "$2" "$dir" || { echo "clone of $2 failed" >&2; return 1; }; fi
    if [ -n "${3:-}" ]; then git -C "$dir" checkout --quiet "$3"; fi
    echo "$1 @ $(git -C "$dir" rev-parse --short HEAD) ($(find "$dir" -name '*.c' | wc -l) C files)"
}
fetch mbb-code-coverage https://github.com/ahueck/mbb-code-coverage.git "${MBB_COVERAGE_REF:-}"
fetch mpi-bugbench https://git-ce.rwth-aachen.de/hpc-public/mpi-bugbench.git "${MBB_BUGBENCH_REF:-}" || echo "MPI-BugBench not fetched (optional)"
