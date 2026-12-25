#!/usr/bin/env bash
# End-to-end verification for WI-018 (heap tracking + sanitizer de-duplication).
#   ./tests/e2e_memory_debug.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
make -C tests/mpi_fixtures cpu
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"
if command -v mpirun >/dev/null 2>&1; then
    L8="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 8"; CC_BIN=mpicc
else
    L8="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 8"; CC_BIN=cc
fi
[ -n "${CRAYPE_VERSION:-}" ] && CC_BIN=cc
export LAUNCH8="${L8}"
SRC=tests/mpi_fixtures/memory_bugs.c
DL=$(grep -n "DONE_LINE" "${SRC}" | cut -d: -f1)
OL=$(grep -n "OOB_LINE" "${SRC}" | cut -d: -f1)
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-mem-e2e.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

echo "=== Suite 1: per-rank heap tracking flags the single leaking rank"
printf 'break memory_bugs.c:%s\ncontinue\nheap\nquit\n' "${DL}" > "${W}/heap.dbg"
./target/debug/mpidbg --batch -x "${W}/heap.dbg" run --heap -- ${L8} ./tests/mpi_fixtures/bin/memory_bugs --leak-rank 3 --iters 20 > "${W}/heap.out" 2>&1
sed -n '/^+ heap/,/^+ quit/p' "${W}/heap.out"
grep -Eq "^heap live: .*\(8 rank\(s\)\)" "${W}/heap.out"
grep -Eq "LEAK\? rank 3: live 1[0-9]{2}\.[0-9] MiB" "${W}/heap.out"
grep -Fq "anomalous ranks: [3]" "${W}/heap.out"

echo "=== Suite 2: TUI shows the heap sparkline + LEAK? badge"
python3 -u tests/e2e_heap_tui.py ./target/debug/mpidbg ./tests/mpi_fixtures/bin/memory_bugs "${DL}"

echo "=== Suite 3: 8-rank ASan heap-buffer-overflow collapses into one finding + rank bitmap"
if ${CC_BIN} -g -O0 -fno-omit-frame-pointer -fsanitize=address "${SRC}" -o "${W}/memory_bugs_asan" 2>"${W}/asan_build.err"; then
    printf 'continue\nsanitizers\nquit\n' > "${W}/san.dbg"
    ./target/debug/mpidbg --batch -x "${W}/san.dbg" run --sanitizers -- ${L8} "${W}/memory_bugs_asan" --oob > "${W}/san.out" 2>&1 || true
    sed -n '/^+ sanitizers/,/^+ quit/p' "${W}/san.out"
    grep -Fq "1 distinct sanitizer finding(s) across 8 rank(s) [0-7]" "${W}/san.out"
    grep -Fq "#1 AddressSanitizer heap-buffer-overflow at oob_write (memory_bugs.c:${OL}) — ranks [0-7] (8)" "${W}/san.out"
else
    echo "  SKIP: this compiler cannot build -fsanitize=address: $(head -2 "${W}/asan_build.err")"
fi
echo "=== WI-018 E2E Memory Debugging PASSED ==="
