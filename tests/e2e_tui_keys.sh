#!/usr/bin/env bash
# TUI key bindings in a real pty: GDB-style `n` steps; a keys.conf remap (`next = j`) takes over and
# the hint bar follows. Steps 3..8 over mpi_hello_world-like code must each advance within 5 s.
#   ./tests/e2e_tui_keys.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-keys-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
APP=./tests/mpi_fixtures/bin/step_diverge
echo "=== default GDB keys: n"
KEY=n ASSERT=3 STEPS=3 python3 -u tests/probe_tui_step.py ./target/debug/mpidbg "${APP}" 4 | tee "${W}/n.out"
grep -q "^next #3" "${W}/n.out"
echo "=== keys.conf remap: next = j, step = ctrl-s"
printf '# test remap\nnext = j\nstep = ctrl-s\n' > "${W}/keys.conf"
MPIDBG_KEYS="${W}/keys.conf" KEY=j ASSERT=3 STEPS=3 python3 -u tests/probe_tui_step.py ./target/debug/mpidbg "${APP}" 4 | tee "${W}/j.out"
grep -q "^next #3" "${W}/j.out"
echo "ALL OK"
