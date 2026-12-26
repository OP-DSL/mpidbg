#!/usr/bin/env bash
# BUG-029, BUG-031: looking at the stack of a *running* job must not stop it when stacks come from GDB (always on
# aarch64, forced here on x86_64), and a slow start-up, which mpidbg samples every few seconds, must finish.
#   ./tests/e2e_running_stack.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
make -C tests/mpi_fixtures cpu >/dev/null
export MPIDBG_FORCE_GDB_STACKS=1
MPICC_BIN="mpicc"; [ -n "${CRAYPE_VERSION:-}" ] && MPICC_BIN="cc"
if command -v mpirun >/dev/null 2>&1; then
    L="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np"
else
    L="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n"
fi
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-running-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
fail() { echo "FAIL: $1"; tail -40 "${W}/$2.out"; exit 1; }

cat > "${W}/ticker.c" <<'C'
/* Rank 0 appends a line to argv[1] every 0.5 s, 20 times. */
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    for (int i = 0; i < 20; i++) {
        usleep(500000);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) {
            FILE *f = fopen(argv[1], "a");
            fprintf(f, "%d\n", i);
            fclose(f);
        }
    }
    MPI_Finalize();
    return 0;
}
C
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer -o "${W}/ticker" "${W}/ticker.c"

echo "=== Suite 1: bt twice on a running job, which then runs to its end"
printf 'set wait-timeout 1\n-continue\nbt\nbt\nset wait-timeout 40\nwait\nranks\nquit\n' > "${W}/bt.dbg"
timeout 90 ./target/debug/mpidbg --batch -x "${W}/bt.dbg" run -- ${L} 2 "${W}/ticker" "${W}/ticks" > "${W}/bt.out" 2>&1 || true
[ "$(wc -l < "${W}/ticks")" -eq 20 ] || fail "the job stopped at tick $(wc -l < "${W}/ticks") of 20" bt
[ "$(grep -c '^\[#0\] main' "${W}/bt.out")" -ge 2 ] || fail "bt on the running job shows no stack" bt
grep -Fq "note: " "${W}/bt.out" || fail "fallback notice missing from CLI output" bt
grep -Fq "using GDB backtraces" "${W}/bt.out" || fail "fallback notice wording missing from CLI output" bt
grep -Eq '^\[0-1\]: exited' "${W}/bt.out" || fail "the ranks did not exit" bt
echo "  ok: two stacks shown, fallback notice printed, all 20 ticks written, both ranks exited"

echo "=== Suite 2: one rank reaches MPI_Init 12 s late; start-up is sampled meanwhile and still finishes"
printf 'ranks\ncontinue\nranks\nquit\n' > "${W}/init.dbg"
SLOW_INIT_SECONDS=12 timeout 90 ./target/debug/mpidbg --batch -x "${W}/init.dbg" run -- ${L} 4 \
    ./tests/mpi_fixtures/bin/slow_init > "${W}/init.out" 2>&1 || fail "slow start-up did not finish" init
grep -q "Stopped after MPI_Init" "${W}/init.out" || fail "no stop after MPI_Init" init
grep -Eq '^\[0-3\]: exited' "${W}/init.out" || fail "the ranks did not run to the end" init
echo "  ok: stopped after MPI_Init, then ran to the end"

# A rank that already has a GDB: that GDB must stop it, read the stack and resume it, unreported.
for force in 1 0; do
    [ "${force}" = 1 ] && export MPIDBG_FORCE_GDB_STACKS=1 || unset MPIDBG_FORCE_GDB_STACKS
    echo "=== Suite 3 (GDB stacks forced: ${force}): bt on a running job after bt and a breakpoint at a stop"
    rm -f "${W}/ticks"
    printf 'set wait-timeout 1\nbt\nbreak ticker.c:18\n-continue\nbt\nbt\ninterrupt\nranks\n-continue\nbt\nset wait-timeout 40\nwait\nranks\nquit\n' > "${W}/att.dbg"
    timeout 90 ./target/debug/mpidbg --batch -x "${W}/att.dbg" run -- ${L} 2 "${W}/ticker" "${W}/ticks" > "${W}/att.out" 2>&1 || true
    [ "$(grep -c '^\[#0\] main' "${W}/att.out")" -ge 4 ] || fail "bt after a breakpoint shows no stack" att
    grep -q "empty stack tree" "${W}/att.out" && fail "empty stack tree" att
    grep -Eq '^\[0-1\]: stopped in main \([^ ]*ticker.c:18\)' "${W}/att.out" || fail "the breakpoint was not reported" att
    # `interrupt` right after a sample is still the user's: both ranks are reported as stopped.
    grep -Fq 'Stopped: [0-1] | Running: []' <<< "$(sed -n '/^+ interrupt/,/^+ -\{0,1\}continue/p' "${W}/att.out")" || fail "interrupt after bt was not reported" att
    [ "$(wc -l < "${W}/ticks")" -eq 20 ] || fail "the job stopped at tick $(wc -l < "${W}/ticks") of 20" att
    echo "  ok: stacks shown, interrupt and breakpoint reported, all 20 ticks written"
done

echo "=== Suite 4: a rank in the middle of a step is left alone, and the step still ends where it should"
cat > "${W}/slow_step.c" <<'C'
#include <mpi.h>
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    volatile int a = 1;
    sleep(5);
    a = 2;
    a = 3;
    MPI_Finalize();
    return 0;
}
C
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer -o "${W}/slow_step" "${W}/slow_step.c"
printf 'break slow_step.c:6\ncontinue\nset wait-timeout 1\n-next\nbt\nset wait-timeout 20\nwait\nranks\nkill\nquit\n' > "${W}/step.dbg"
timeout 60 ./target/debug/mpidbg --batch -x "${W}/step.dbg" run -- ${L} 2 "${W}/slow_step" > "${W}/step.out" 2>&1 || true
grep -Fq 'No stack from [0-1]: running' "${W}/step.out" || fail "no explanation for the missing stack" step
grep -Eq '^\[0-1\]: stopped in main \([^ ]*slow_step.c:7\)' "${W}/step.out" || fail "the step did not end on line 7" step
echo "  ok: explained, and the step ended on the next line"

echo "=== Suite 5: top frames at startup hold, interrupt, and crash trap + notice in --offline --agent digest"
export MPIDBG_FORCE_GDB_STACKS=1
cat > "${W}/stop_frames.c" <<'C'
#include <mpi.h>
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    sleep(3);
    MPI_Finalize();
    return 0;
}
C
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer -o "${W}/stop_frames" "${W}/stop_frames.c"
printf 'ranks\nset wait-timeout 1\n-continue\ninterrupt\nranks\nkill\nquit\n' > "${W}/stops.dbg"
timeout 60 ./target/debug/mpidbg --batch -x "${W}/stops.dbg" run --start-at mpi-init -- ${L} 2 "${W}/stop_frames" > "${W}/stops.out" 2>&1 || true
grep -Eq '^\[0-1\]: stopped in ' "${W}/stops.out" || fail "startup hold or interrupt missing top frame" stops
# After interrupt, confirm a stopped frame is shown (not bare rank list with no frame).
grep -Eq 'stopped in ' <<< "$(sed -n '/^+ interrupt/,/^+ kill/p' "${W}/stops.out")" || fail "interrupt reported no top frame" stops

cat > "${W}/crash_test.c" <<'C'
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 1) {
        volatile int *p = 0;
        *p = 42;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
C
${MPICC_BIN} -g -O0 -fno-omit-frame-pointer -o "${W}/crash_test" "${W}/crash_test.c"
timeout 60 ./target/debug/mpidbg --offline --agent -o "${W}/crash_rep" run -- ${L} 2 "${W}/crash_test" > "${W}/crash.out" 2>&1 || true
[ -f "${W}/crash_rep.md" ] || fail "missing crash_rep.md digest" crash
grep -Fq -- "- **Note:** " "${W}/crash_rep.md" || fail "fallback notice missing from agent digest" crash
grep -Fq "using GDB backtraces" "${W}/crash_rep.md" || fail "fallback notice wording missing from agent digest" crash
grep -Fq "crash_test.c:" "${W}/crash_rep.md" || fail "crash top frame location missing from agent digest" crash
echo "  ok: top frames reported at startup hold, interrupt, and crash trap; notice present in digest"
echo "=== BUG-029/BUG-031 E2E running stack PASSED ==="
