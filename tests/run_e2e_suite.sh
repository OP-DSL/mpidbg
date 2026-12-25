#!/usr/bin/env bash
# Runs the single-node e2e scripts in sequence and prints one pass/fail line each.
#   ./tests/run_e2e_suite.sh [script-name ...]
set -uo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p target
LIST="${*:-e2e_cli_session e2e_start_main e2e_start_at e2e_array_viewer e2e_communicators e2e_msgq_deadlock e2e_watchpoints e2e_action_points e2e_step_diverge e2e_tui_session e2e_tui_keys e2e_crash_triage e2e_hybrid_omp}"
fail=0
for t in $LIST; do
    ./tests/$t.sh > "target/suite_$t.log" 2>&1; rc=$?
    echo "$t rc=$rc"
    [ "$rc" = 0 ] || fail=1
done
exit $fail
