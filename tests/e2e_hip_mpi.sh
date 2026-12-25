#!/usr/bin/env bash
# End-to-end verification for WI-015 (HIP/ROCm device debugging of MPI ranks with rocgdb).
# On LUMI (MI250X) / ARCHER2 (MI210), inside a 2-task GPU allocation:
#   module load craype-accel-amd-gfx90a rocm
#   srun-less: ./tests/e2e_hip_mpi.sh     (launch with the allocation's srun)
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi   # when started by `srun -n 2`, run once
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins
mkdir -p tests/mpi_fixtures/bin
ROCM_PATH="${ROCM_PATH:-$(dirname "$(dirname "$(readlink -f "$(command -v hipcc)")")")}"
# NB: no MPICH_GPU_SUPPORT_ENABLED: the fixture uses host buffers (GTL is not linked).
CC -x hip -g -O0 --offload-arch="${HIP_ARCH:-gfx90a}" -o tests/mpi_fixtures/bin/vecadd_hip_mpi \
    tests/mpi_fixtures/vecadd_hip_mpi.hip -L"${ROCM_PATH}/lib" -lamdhip64 2>/dev/null
LAUNCH2="${LAUNCH2:-srun --overlap -n 2 --gpus-per-node=2 ${MPIDBG_GPU_SRUN_EXTRA:-}}"
export LAUNCH2
BIN=./tests/mpi_fixtures/bin/vecadd_hip_mpi
SRC=tests/mpi_fixtures/vecadd_hip_mpi.hip
KL=$(grep -n "KERNEL_LINE" "${SRC}" | cut -d: -f1)
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-hip-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
need() { grep -Fq -- "$2" "$1" || { echo "FAIL: missing: $2"; tail -40 "$1"; exit 1; }; }

echo "=== Suite 1: kernel breakpoint on 2 ranks, wave focus, locals/shared memory, lane switch"
{
    echo "break vecadd_hip_mpi.hip:${KL}"
    echo "continue"
    echo "gpu"
    echo "print idx"
    echo "print tile[5]"
    echo "@[1] gpu lane 5"
    echo "@[1] print idx"
    echo "bt"
    echo "kill"
    echo "quit"
} > "${W}/k.dbg"
timeout 300 ./target/debug/mpidbg --batch -x "${W}/k.dbg" run -- ${LAUNCH2} ${BIN} 2>&1 | tee "${W}/k.out"
need "${W}/k.out" "vecadd_hip_mpi.hip:${KL}) [AMDGPU dev "
need "${W}/k.out" "lane 0 · workgroup (0,0,0) · active lanes 0xffffffffffffffff (64/64)]"
need "${W}/k.out" "[0-1]: idx = 0"
need "${W}/k.out" "[0]: tile[5] = 1"
need "${W}/k.out" "[1]: tile[5] = 2"
need "${W}/k.out" "lane 5 · workgroup (0,0,0)"
need "${W}/k.out" "[1]: idx = 5"
need "${W}/k.out" "[#0] saxpy_mpi_kernel ("

echo "=== Suite 2: device out-of-bounds write is caught and attributed to the offending rank"
printf 'continue\nranks\ngpu\nkill\nquit\n' > "${W}/f.dbg"
timeout 300 ./target/debug/mpidbg --batch -x "${W}/f.dbg" run -- ${LAUNCH2} ${BIN} --gpu-fault 2>&1 | tee "${W}/f.out"
need "${W}/f.out" "Faulting: [1]"
grep -Eq '^\[1\]: FAULT stopped in saxpy_mpi_kernel' "${W}/f.out" \
    || { echo "FAIL: device fault not attributed to rank 1 in saxpy_mpi_kernel"; exit 1; }

echo "=== Suite 3: TUI focus line (pty)"
GPU_KIND=hip python3 -u tests/e2e_cuda_tui.py ./target/debug/mpidbg ${BIN} "${KL}"
echo "=== WI-015 E2E HIP+MPI PASSED ==="
