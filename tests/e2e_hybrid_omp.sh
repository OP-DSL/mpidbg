#!/usr/bin/env bash
# End-to-end verification for WI-016 (runtime helper-thread filtering + OpenMP thread grouping).
#   cpus-per-task=4 -- './tests/e2e_hybrid_omp.sh'
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
make -C tests/mpi_fixtures cpu
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"
if command -v mpirun >/dev/null 2>&1; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-omp-e2e.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

echo "=== Suite 1: pure-MPI ranks show 1 main thread by default; helper threads only on request"
cat > "${W}/mpi.dbg" <<'DBG'
break ring_c.c:26
continue
threads
stree
set show-system-threads on
stree
quit
DBG
./target/debug/mpidbg --batch -x "${W}/mpi.dbg" run -- ${L4} ./tests/mpi_fixtures/bin/ring_c > "${W}/mpi.out" 2>&1
sed -n '/^+ threads/,/^+ quit/p' "${W}/mpi.out"
DEFAULT_TREE="$(awk '/^\+ stree/{c++; if (c == 1) on = 1} /^\+ set show-system-threads/{on = 0} on' "${W}/mpi.out")"
grep -q "\[system threads\]" <<<"${DEFAULT_TREE}" && { echo "FAIL: default tree shows system threads"; exit 1; }
grep -q "\[OpenMP workers\]\|\[other threads\]" <<<"${DEFAULT_TREE}" && { echo "FAIL: default tree shows non-main threads"; exit 1; }
grep -Eq "^\[#0\] main .* 4 rank\(s\) \[0-3\]" <<<"${DEFAULT_TREE}" || { echo "FAIL: main root"; exit 1; }
if grep -Eq "\[0-3\]: 1 main, [0-9]+ system" "${W}/mpi.out"; then
    echo "  ok: runtime helper threads detected and hidden by default"
    sed -n '/^show-system-threads on/,$p' "${W}/mpi.out" | grep -q "\[system threads\]" || { echo "FAIL: toggle"; exit 1; }
    echo "  ok: show-system-threads on reveals [system threads]"
else
    echo "  note: this MPI starts no helper threads (only main threads present)"
fi
echo "  ok: default Parallel Stack Tree shows exactly the main thread per rank"

echo "=== Suite 2: MPI + OpenMP (OMP_NUM_THREADS=4) groups (rank, OpenMP thread) in the tree"
cat > "${W}/omp.dbg" <<'DBG'
break omp_marker
continue
threads
stree
quit
DBG
OMP_NUM_THREADS=4 ./target/debug/mpidbg --batch -x "${W}/omp.dbg" run -- ${L4} ./tests/mpi_fixtures/bin/hybrid_omp > "${W}/omp.out" 2>&1
sed -n '/^+ threads/,/^+ quit/p' "${W}/omp.out"
grep -Eq "\[0-3\]: 1 main, 3 OpenMP" "${W}/omp.out" || { echo "FAIL: thread mix"; exit 1; }
grep -Eq "\[OpenMP workers\] — 4 rank\(s\) \[0-3\] ×12 threads" "${W}/omp.out" || { echo "FAIL: OpenMP group"; exit 1; }
grep -Eq "omp_work .*×12 threads" "${W}/omp.out" || { echo "FAIL: workers in omp_work"; exit 1; }
grep -Eq "omp_marker .*4 rank\(s\) \[0-3\]" "${W}/omp.out" || { echo "FAIL: main threads at marker"; exit 1; }
echo "  ok: 4 ranks x (1 main + 3 OpenMP workers) grouped as [OpenMP workers] x12 threads"
echo "=== Suite 3 (WI-027): thread-qualified scopes — @[0-3].main / .t1 / .omp print, locals, bt"
cat > "${W}/thr.dbg" <<'DBG'
break omp_marker
continue
@[0-3].main print $_thread
@[1].t1 print $_thread
@[0-3].main print rank
@[0-3].omp print $_thread
@[0-3].omp print sink
[0-1].main locals
@[0-1].omp bt
@[0].t99 print rank
@[0-3].omp ranks
print rank
quit
DBG
OMP_NUM_THREADS=4 ./target/debug/mpidbg --batch -x "${W}/thr.dbg" run -- ${L4} ./tests/mpi_fixtures/bin/hybrid_omp > "${W}/thr.out" 2>&1 || true  # error cases below make batch exit non-zero
sed -n '/^+ @\[0-3\].main print rank/,$p' "${W}/thr.out"
chk() { grep -Eq -- "$1" "${W}/thr.out" || { echo "FAIL: $2 (pattern: $1)"; exit 1; }; }
chk "^\[0-3\]: \\\$_thread = 1$" ".main selects the leader thread on every rank"
chk "^\[1\]: \\\$_thread = 1$" ".t1 selects GDB thread 1"
chk "^\[2\]: rank = 2$" "frame-local print works through the thread scope"
chk "^\[0-3\]: \\\$_thread = t[0-9]+=[0-9]+, t[0-9]+=[0-9]+, t[0-9]+=[0-9]+" "per-thread values listed when workers differ"
chk "^\[0-3\]: sink = " "identical value across OpenMP workers collapses"
chk "\[OpenMP workers\]" "bt on .omp shows OpenMP workers"
chk "omp_work" "bt on .omp shows worker frames"
sed -n '/^+ @\[0-1\].omp bt/,/^+ @\[0\].t99/p' "${W}/thr.out" | grep -q "omp_marker" && { echo "FAIL: .omp bt must not show the main thread"; exit 1; }
chk "no \`\.t99\` thread" "missing thread reports an error"
chk "thread qualifier .* applies to print, assign, locals and bt only" "qualifier rejected for other commands"
echo "  ok: .main/.t1/.omp scopes evaluate on the selected threads and restore GDB's selection"
echo "=== WI-016/WI-027 E2E Hybrid OpenMP PASSED ==="
