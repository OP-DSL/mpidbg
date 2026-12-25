#!/usr/bin/env bash
# End-to-end verification for WI-021 (Python frames stitched into the Parallel Stack Tree).
#   ./tests/e2e_python_mpi.sh
# Needs a CPython 3.12 with development headers and mpi4py (set PYENV to a venv; default ~/pyenv/v312).
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
PYENV="${PYENV:-$HOME/pyenv/v312}"
PY="${PYENV}/bin/python"
INC="$("${PY}" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')"
F=tests/py_fixtures
mpicc -shared -fPIC -g -O0 -I"${INC}" -o "${F}/cext.so" "${F}/cext.c"
AL=$(grep -n ALLREDUCE_LINE "${F}/cext.c" | cut -d: -f1)
if command -v mpirun >/dev/null 2>&1; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-py-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
export PYTHONPATH="${PWD}/${F}"

echo "=== 4-rank mpi4py + C extension: ranks 0,2,3 wait in MPI_Allreduce, rank 1 sleeps in Python"
printf 'set wait-timeout 3\ncontinue\ninterrupt\nstree\nquit\n' > "${W}/p.dbg"
./target/debug/mpidbg --batch -x "${W}/p.dbg" run -- ${L4} "${PY}" "${F}/script.py" > "${W}/p.out" 2>&1 || true
cat "${W}/p.out"
need() { grep -Eq -- "$1" "${W}/p.out" || { echo "FAIL: $2 (pattern: $1)"; exit 1; }; }
need "script.py:[0-9]+\)" "Python frames carry file:line"
need "<module> \(script.py:" "module frame"
need "Solver.step \(script.py:" "method frame with qualified name"
need "run \(script.py:" "function frame"
need "c_kernel" "C extension frame"
# Exact lines, not just "some line" (PR 17 review): ranks 0,2,3 wait in c_kernel called from Solver.step (11),
# called from run (17); rank 1 sleeps in run (16), and the tree merges the two run frames as 16-17; every
# rank is in <module> at the print (21).
need "Solver.step \(script.py:11\)" "Solver.step at its c_kernel call (line 11)"
need "run \(script.py:16-17\)" "run at time.sleep (16, rank 1) and at Solver().step (17, the others)"
need "<module> \(script.py:21\)" "<module> at the print (line 21)"
need "MPI_Allreduce" "MPI frame"
# Unified order, innermost first in the tree (outermost at the root): <module> -> run -> Solver.step -> c_kernel
awk '/^\+ stree/{on=1} on' "${W}/p.out" | grep -n -E "<module>|run \(|Solver.step|c_kernel" | head
if grep -Eq "_PyEval_EvalFrameDefault|_PyFunction_Vectorcall|_TAIL_CALL_" "${W}/p.out"; then
    echo "FAIL: CPython plumbing frames should be hidden"; exit 1
fi

# BUG-028: two interpreter entries on one C stack. Each entry's Python frames must sit on their own side of the C
# frames between them: <module> -> run -> builtin_sorted -> Key.__lt__ -> time_sleep (outermost first in the tree).
echo "=== Python -> C (sorted) -> Python: order of the stitched frames"
line_of() { grep -n "$1" "${F}/script_nested.py" | cut -d: -f1; }
printf 'set wait-timeout 2\ncontinue\ninterrupt\nstree\nquit\n' > "${W}/nested.dbg"
./target/debug/mpidbg --batch -x "${W}/nested.dbg" run -- ${L4} "${PY}" "${F}/script_nested.py" > "${W}/nested.out" 2>&1 || true
cat "${W}/nested.out"
ORDER="$(awk '/^\+ stree/{on=1} on' "${W}/nested.out" | sed -nE 's/^.*\[#[0-9]+\] //p' | grep -oE "^(<module> \([^)]*\)|run \([^)]*\)|builtin_sorted|Key\.__lt__ \([^)]*\)|time_sleep)" | paste -sd'|' -)"
WANT="<module> (script_nested.py:$(line_of NESTED_MODULE_LINE))|run (script_nested.py:$(line_of NESTED_CALL_LINE))|builtin_sorted|Key.__lt__ (script_nested.py:$(line_of NESTED_SLEEP_LINE))|time_sleep"
[ "${ORDER}" = "${WANT}" ] || { echo "FAIL: nested Python frames out of order"; echo "  want ${WANT}"; echo "  got  ${ORDER}"; exit 1; }
if grep -Eq "_PyEval_EvalFrameDefault|_TAIL_CALL_" "${W}/nested.out"; then
    echo "FAIL: CPython plumbing frames should be hidden in the nested run"; exit 1
fi

# WI-097: when running on a free-threaded build (e.g. CPython 3.14t with GIL disabled),
# also run a multi-threaded fixture so a spawned worker thread exercises `co_tlbc` (tlbc_index > 0)
# and verify the exact non-firstline source line numbers.
if "${PY}" -c 'import sys; sys.exit(0 if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled() else 1)'; then
    echo "=== Free-threaded Python worker thread check (co_tlbc path)"
    SLEEP_LINE=$(grep -n WORKER_SLEEP_LINE "${F}/script_threaded.py" | cut -d: -f1)
    CALL_LINE=$(grep -n WORKER_CALL_LINE "${F}/script_threaded.py" | cut -d: -f1)
    if command -v mpirun >/dev/null 2>&1; then
        L2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
    else
        L2="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 2"
    fi
    printf 'set wait-timeout 2\ncontinue\ninterrupt\nstree\nquit\n' > "${W}/ft.dbg"
    ./target/debug/mpidbg --batch -x "${W}/ft.dbg" run -- ${L2} "${PY}" "${F}/script_threaded.py" > "${W}/ft.out" 2>&1 || true
    cat "${W}/ft.out"
    grep -Eq "worker_inner \(script_threaded\.py:${SLEEP_LINE}\)" "${W}/ft.out" || {
        echo "FAIL: free-threaded worker_inner missing exact line ${SLEEP_LINE} (co_tlbc path)"; exit 1;
    }
    grep -Eq "worker_entry \(script_threaded\.py:${CALL_LINE}\)" "${W}/ft.out" || {
        echo "FAIL: free-threaded worker_entry missing exact line ${CALL_LINE} (co_tlbc path)"; exit 1;
    }
    if grep -Eq "_PyEval_EvalFrameDefault|_TAIL_CALL_" "${W}/ft.out"; then
        echo "FAIL: CPython plumbing frames should be hidden in free-threaded run"; exit 1
    fi
fi
echo "=== WI-021/WI-097 E2E Python+MPI PASSED (${PY}) ==="
