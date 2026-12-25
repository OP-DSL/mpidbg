#!/usr/bin/env bash
# Tier-A verification (WI-039): parser unit tests, then the curated corpus through `mpidbg --offline`.
# Run on cl in a bounded allocation (one task; the harness launches its own MPI jobs):
#   ./tests/e2e_tier_a_mbb.sh
# Extra arguments go to run_tier_a.py (e.g. --corpus /tmp/mpidbg-mbb-cache/..., --only co_, --no-assert).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Python >= 3.7 is needed (some clusters default to 3.6).
PY=python3
for c in python3.12 python3.11 python3.10 python3.9 python3.8 python3.7; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
"$PY" tests/tier_a_mbb/test_mbb.py
[ -x target/debug/mpidbg ] || cargo build --bins
exec "$PY" tests/tier_a_mbb/run_tier_a.py "$@"
