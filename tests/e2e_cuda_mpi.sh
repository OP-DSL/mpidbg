#!/usr/bin/env bash
# End-to-end verification for WI-015 (CUDA device debugging of MPI ranks with cuda-gdb).
#   gpus=2 -- './tests/e2e_cuda_mpi.sh'
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu cuda >/dev/null

if command -v mpirun >/dev/null 2>&1; then
    LAUNCH2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
else
    LAUNCH2="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 2"
fi
export LAUNCH2
BIN=./tests/mpi_fixtures/bin/vecadd_cuda_mpi
SRC=tests/mpi_fixtures/vecadd_cuda_mpi.cu
KL=$(grep -n "KERNEL_LINE" "${SRC}" | cut -d: -f1)
FL=$(grep -n "FAULT_LINE" "${SRC}" | cut -d: -f1)
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-cuda-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() {  # $1 = output file, $2 = fixed string
    if ! grep -Fq -- "$2" "$1"; then
        echo "FAIL: missing: $2"
        tail -40 "$1"
        exit 1
    fi
}

echo "=== Suite 1: kernel breakpoint on 2 ranks, device focus, locals/shared memory/registers, focus switch"
{
    echo "break vecadd_cuda_mpi.cu:${KL}"
    echo "continue"
    echo "gpu"
    echo "print idx"
    echo "print tile[5]"
    echo 'print $R0'
    echo "@[1] gpu block (1,0,0) thread (5,0,0)"
    echo "@[1] print idx"
    echo "@[1] print tile[5]"
    echo "bt"
    echo "kill"
    echo "quit"
} > "${W}/k.dbg"
timeout 300 ./target/debug/mpidbg --batch -x "${W}/k.dbg" run -- ${LAUNCH2} ${BIN} 2>&1 | tee "${W}/k.out"
need "${W}/k.out" "Breakpoint #1 at vecadd_cuda_mpi.cu:${KL}"
need "${W}/k.out" "stopped in saxpy_mpi_kernel (vecadd_cuda_mpi.cu:${KL}) [CUDA dev "
need "${W}/k.out" "lane 0 · block (0,0,0) thread (0,0,0) · active lanes 0xffffffff (32/32)]"
need "${W}/k.out" "[0-1]: idx = 0"
need "${W}/k.out" "[0]: tile[5] = 1"
need "${W}/k.out" "[1]: tile[5] = 2"
grep -Eq '^\[[0-9-]+\]: \$R0 = -?[0-9]+' "${W}/k.out" || { echo "FAIL: \$R0 register"; exit 1; }
need "${W}/k.out" "lane 5 · block (1,0,0) thread (5,0,0)"
need "${W}/k.out" "[1]: idx = 69"
need "${W}/k.out" "saxpy_mpi_kernel (vecadd_cuda_mpi.cu:${KL})"

echo "=== Suite 2: device out-of-bounds write is caught and attributed to the offending rank"
printf 'continue\nranks\ngpu\nkill\nquit\n' > "${W}/f.dbg"
timeout 300 ./target/debug/mpidbg --batch -x "${W}/f.dbg" run -- ${LAUNCH2} ${BIN} --gpu-fault 2>&1 | tee "${W}/f.out"
# Device exceptions are reported at the warp PC, which may trail the faulting store by a line or two.
grep -Eq "^\[1\]: FAULT stopped in saxpy_mpi_kernel \(vecadd_cuda_mpi.cu:($((FL))|$((FL+1))|$((FL+2)))\) \[CUDA dev" "${W}/f.out" \
    || { echo "FAIL: device fault not attributed to rank 1 in saxpy_mpi_kernel near line ${FL}"; exit 1; }
need "${W}/f.out" "— CUDA_EXCEPTION_"
need "${W}/f.out" "Faulting: [1]"

echo "=== Suite 3: TUI (Rank, Device, SM, Warp, Lane) focus line (pty)"
python3 -u tests/e2e_cuda_tui.py ./target/debug/mpidbg ${BIN} "${KL}"

echo "=== WI-015 E2E CUDA+MPI PASSED ==="
