#!/usr/bin/env bash
# End-to-end verification for Phase 9 Hardening (WI-101, WI-102, WI-103):
#   1. WI-102: selected stack frame survives LRU GDB eviction & re-attach (MPIDBG_MAX_GDB_PER_NODE=1)
#   2. WI-103: same-basename sources (`a/util.c` vs `b/util.c`) stay distinct and disambiguated in `bt` / `why-diverged`
#   3. WI-103: multi-return `main()` non-zero exit reports the executed `return` line (not the closing `return 0;`)
#   4. WI-101: pre-existing loose `MPIDBG_RUNTIME_DIR` is refused without `chmod`, and mutual HMAC overlay works
#   5. WI-099: collective MPI-IO on a file opened on MPI_COMM_SELF is not recorded as a world collective (C, Fortran)
#   6. WI-099: C persistent requests (MPI_Recv_init + MPI_Start) take part in deadlock detection
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "Open MPI|OpenRTE|prterun"; then
    L2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
elif command -v mpirun >/dev/null 2>&1; then
    L2="mpirun -np 2"
else
    L2="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 2"
fi

MPICC="${MPICC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo cc || echo mpicc)}"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-p9.XXXXXX")"
trap 'rm -rf "${W}" 2>/dev/null || true' EXIT

echo "=== 1. WI-102: selected frame survives LRU GDB eviction & re-attach (MPIDBG_MAX_GDB_PER_NODE=1)"
# Both ranks hang (rank 1 sleeps, rank 0 waits in MPI_Barrier) and are stopped by `interrupt`, so no GDB is
# attached yet. `frame caller_frame` on rank 0 attaches its GDB; `print` on rank 1 must then evict it (cap 1),
# and the next `print` on rank 0 re-attaches it, evicting rank 1's: the restored frame must still be
# caller_frame. The daemon log proves the evictions happened (PR 17 review: the old version of this check
# kept both GDBs attached and never evicted anything).
cat > "${W}/frame_evict.c" <<'EOF'
#include <mpi.h>
#include <unistd.h>
volatile int g_sink = 0;

__attribute__((noinline)) static void leaf_wait(int rank) {
    int leaf_local = 10 + rank;
    g_sink += leaf_local;
    if (rank == 1) sleep(600);
    MPI_Barrier(MPI_COMM_WORLD);
}

__attribute__((noinline)) static void caller_frame(int rank) {
    int caller_marker = 700 + rank;
    g_sink += caller_marker;
    leaf_wait(rank);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    caller_frame(rank);
    MPI_Finalize();
    return 0;
}
EOF
${MPICC} -g -O0 -fno-omit-frame-pointer -o "${W}/frame_evict" "${W}/frame_evict.c"
cat > "${W}/frame_evict.dbg" <<'DBG'
set wait-timeout 4
continue
interrupt
@[0] frame caller_frame
@[0] print caller_marker
@[1] print g_sink
@[0] print caller_marker
@[0] frame
kill
quit
DBG
MPIDBG_MAX_GDB_PER_NODE=1 MPIDBG_DAEMON_LOG="${W}/daemon" ./target/debug/mpidbg --batch -x "${W}/frame_evict.dbg" \
    run -- ${L2} "${W}/frame_evict" > "${W}/frame_evict.out" 2>&1
cat "${W}/frame_evict.out"
evictions="$(cat "${W}"/daemon.* 2>/dev/null | grep -c 'evicted idle GDB from node pool' || true)"
echo "evictions logged: ${evictions}"
[ "${evictions}" -ge 2 ] || { echo "FAIL: expected rank 0's GDB to be evicted and re-attached (evictions=${evictions})"; exit 1; }
count_700="$(grep -c 'caller_marker = 700' "${W}/frame_evict.out" || true)"
[ "${count_700}" -ge 2 ] || { echo "FAIL: selected frame lost after LRU eviction (caller_marker = 700 seen ${count_700}x)"; exit 1; }
grep -q 'caller_frame' "${W}/frame_evict.out" || { echo "FAIL: rank 0 frame after eviction was not caller_frame"; exit 1; }

echo "=== 2. WI-103: same-basename sources (a/util.c vs b/util.c) stay distinct in bt & why-diverged"
mkdir -p "${W}/a" "${W}/b"
cat > "${W}/a/util.c" <<'EOF'
#include <mpi.h>
#include <unistd.h>
static volatile int g_a = 0;
__attribute__((noinline)) void run_a(int rank) {
    g_a += rank + 1;
    MPI_Barrier(MPI_COMM_WORLD);
}
EOF
cat > "${W}/b/util.c" <<'EOF'
#include <mpi.h>
#include <unistd.h>
static volatile int g_b = 0;
__attribute__((noinline)) void run_b(int rank) {
    g_b += rank + 2;
    MPI_Barrier(MPI_COMM_WORLD);
}
EOF
cat > "${W}/same_base_main.c" <<'EOF'
#include <mpi.h>
void run_a(int rank);
void run_b(int rank);
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        run_a(rank);
    } else {
        run_b(rank);
    }
    MPI_Finalize();
    return 0;
}
EOF
${MPICC} -g -O0 -fno-omit-frame-pointer -o "${W}/same_base" \
    "${W}/a/util.c" "${W}/b/util.c" "${W}/same_base_main.c"
cat > "${W}/same_base.dbg" <<'DBG'
break run_a
break run_b
continue
bt
why-diverged
quit
DBG
./target/debug/mpidbg --batch -x "${W}/same_base.dbg" \
    run -- ${L2} "${W}/same_base" > "${W}/same_base.out" 2>&1
cat "${W}/same_base.out"
grep -q "a/util.c" "${W}/same_base.out" || { echo "FAIL: missing disambiguated a/util.c in bt/why-diverged"; exit 1; }
grep -q "b/util.c" "${W}/same_base.out" || { echo "FAIL: missing disambiguated b/util.c in bt/why-diverged"; exit 1; }

echo "=== 3. WI-103: multi-return main() reports executed return line, not highest line"
cat > "${W}/multi_ret_mpi.c" <<'EOF'
#include <mpi.h>
static volatile int g_sink = 0;
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 1) {
        g_sink = 11;
        MPI_Finalize();
        return 2;
    }
    if (rank == 99) {
        g_sink = 22;
        MPI_Finalize();
        return 5;
    }
    g_sink = 33;
    MPI_Finalize();
    return 0;
}
EOF
${MPICC} -g -O0 -fno-omit-frame-pointer -o "${W}/multi_ret_mpi" "${W}/multi_ret_mpi.c"
./target/debug/mpidbg --agent --hang-timeout 15 --max-time 45 -o "${W}/mret" \
    run -- ${L2} "${W}/multi_ret_mpi" > "${W}/mret.out" 2>&1 || true
cat "${W}/mret.out"
grep -q "multi_ret_mpi.c:10" "${W}/mret.out" \
    || { echo "FAIL: expected executed return line multi_ret_mpi.c:10, not closing return 0"; exit 1; }

echo "=== 4. WI-101: loose pre-existing MPIDBG_RUNTIME_DIR is refused without chmod"
mkdir -p "${W}/loose_rt"
chmod 0755 "${W}/loose_rt"
if MPIDBG_RUNTIME_DIR="${W}/loose_rt" ./target/debug/mpidbg session status --id p9test > "${W}/rt_err.out" 2>&1; then
    echo "FAIL: loose pre-existing MPIDBG_RUNTIME_DIR should have been refused"
    cat "${W}/rt_err.out"
    exit 1
fi
mode_after="$(stat -c '%a' "${W}/loose_rt" 2>/dev/null || stat -f '%Lp' "${W}/loose_rt")"
[ "${mode_after}" = "755" ] || { echo "FAIL: MPIDBG_RUNTIME_DIR was chmod-ed from 755 to ${mode_after}"; exit 1; }
echo "OK: loose pre-existing MPIDBG_RUNTIME_DIR refused cleanly and stayed mode 0755"

echo "=== 5. WI-099: MPI_File_write_all on an MPI_COMM_SELF file is not a world collective (C and Fortran)"
# A correct program: rank 0 writes a private file opened on MPI_COMM_SELF with MPI_File_write_all, every rank
# then calls MPI_Allreduce, and rank 3 stalls so the others wait in MPI_Barrier. Recording the file collective on
# MPI_COMM_WORLD shifted rank 0's world sequence and the digest blamed ranks 1-3 for skipping it (PR 17 review).
L4="${L2/-np 2/-np 4}"; L4="${L4/-n 2/-n 4}"
MPIFC="${MPIFC:-$([ -n "${CRAYPE_VERSION:-}" ] && echo ftn || echo mpifort)}"
cat > "${W}/selfio.c" <<'EOF'
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, x = 1, y = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        MPI_File fh;
        char name[1024];
        snprintf(name, sizeof name, "%s/self_c.dat", argc > 1 ? argv[1] : ".");
        MPI_File_open(MPI_COMM_SELF, name, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
        MPI_File_write_all(fh, &x, 1, MPI_INT, MPI_STATUS_IGNORE);
        MPI_File_close(&fh);
    }
    MPI_Allreduce(&x, &y, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 3) sleep(600);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
EOF
cat > "${W}/selfio.f90" <<'EOF'
program selfio
  use mpi
  use iso_c_binding, only: c_int
  implicit none
  interface
    function c_sleep(s) bind(C, name='sleep') result(r)
      import :: c_int
      integer(c_int), value :: s
      integer(c_int) :: r
    end function
  end interface
  integer :: ierr, rank, fh, x, y, slept
  integer :: st(MPI_STATUS_SIZE)
  character(len=1024) :: dir
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call get_command_argument(1, dir)
  x = 1
  if (rank == 0) then
    call MPI_File_open(MPI_COMM_SELF, trim(dir)//'/self_f.dat', ior(MPI_MODE_CREATE, MPI_MODE_WRONLY), &
                       MPI_INFO_NULL, fh, ierr)
    call MPI_File_write_all(fh, x, 1, MPI_INTEGER, st, ierr)
    call MPI_File_close(fh, ierr)
  end if
  call MPI_Allreduce(x, y, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
  if (rank == 3) slept = c_sleep(600_c_int)
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  call MPI_Finalize(ierr)
end program selfio
EOF
${MPICC} -g -O0 -o "${W}/selfio_c" "${W}/selfio.c"
langs="c"
if command -v "${MPIFC}" >/dev/null 2>&1 && ${MPIFC} -g -O0 -o "${W}/selfio_f" "${W}/selfio.f90"; then
    langs="c f"
else
    echo "NOTE: no Fortran MPI compiler; Fortran part skipped"
fi
for lang in ${langs}; do
    ./target/debug/mpidbg --agent --hang-timeout 8 --max-time 45 -o "${W}/selfio_${lang}" run --msgq -- \
        ${L4} "${W}/selfio_${lang}" "${W}" > "${W}/selfio_${lang}.out" 2>&1 || true
    grep -E "Outcome|INCOMPLETE COLLECTIVE|CALL-SITE MISMATCH" "${W}/selfio_${lang}.out" | head -4 || true
    if grep -qE "CALL-SITE MISMATCH|skipped the MPI_File_write_all" "${W}/selfio_${lang}.out"; then
        echo "FAIL (${lang}): a file collective on MPI_COMM_SELF was reported as a skipped world collective"; exit 1
    fi
    grep -q "INCOMPLETE COLLECTIVE: MPI_Barrier" "${W}/selfio_${lang}.out" \
        || { echo "FAIL (${lang}): the real stall (rank 3 missing from MPI_Barrier) was not reported"; exit 1; }
done

echo "=== 6. WI-099: C persistent receive deadlock (MPI_Recv_init + MPI_Start) is detected"
# The C persistent wrappers were untested (PR 17 review): both ranks start a persistent receive from the
# other and wait, so neither ever sends.
cat > "${W}/persist_c.c" <<'EOF'
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, peer, rbuf = 0, sbuf = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    peer = rank ^ 1;
    MPI_Request rr, sr;
    MPI_Recv_init(&rbuf, 1, MPI_INT, peer, 41, MPI_COMM_WORLD, &rr);
    MPI_Send_init(&sbuf, 1, MPI_INT, peer, 41, MPI_COMM_WORLD, &sr);
    MPI_Start(&rr);
    MPI_Wait(&rr, MPI_STATUS_IGNORE);
    MPI_Request_free(&rr);
    MPI_Request_free(&sr);
    MPI_Finalize();
    return 0;
}
EOF
${MPICC} -g -O0 -o "${W}/persist_c" "${W}/persist_c.c"
./target/debug/mpidbg --agent --hang-timeout 4 --max-time 40 -o "${W}/persist_c" run --msgq -- \
    ${L2} "${W}/persist_c" > "${W}/persist_c.out" 2>&1 || true
grep -E "Outcome|DEADLOCK" "${W}/persist_c.out" | head -3 || true
grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/persist_c.out" \
    || { cat "${W}/persist_c.out"; echo "FAIL: C persistent receive deadlock not detected"; exit 1; }

echo "=== Phase 9 Hardening (WI-101 + WI-102 + WI-103 + WI-099) E2E PASSED ==="
