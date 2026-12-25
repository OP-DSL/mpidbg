#!/usr/bin/env bash
# End-to-end verification for WI-082 on a real CUDA GPU node (`srun -p gpu --gres=gpu:1`).
# Tests:
#   1. `--heap`: cudaMalloc/cudaMallocManaged/cudaFree per-device & host-site tracking + exit GPU leak report
#   2. `ptrinfo d_buf`: live GPU device pointer classification with host allocation stack
#   3. `--gpu-memcheck`: CUDA 12 `compute-sanitizer --tool memcheck` OOB kernel write aggregated across ranks
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v nvcc >/dev/null 2>&1 || ! command -v compute-sanitizer >/dev/null 2>&1; then
    echo "SKIP: nvcc or compute-sanitizer not in PATH"
    exit 0
fi

W="$(mktemp -d "/tmp/mpidbg-wi082.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

MPI_INC="$(mpicc --showme:incdirs | awk '{print "-I"$1}')"
MPI_LIBDIR="$(mpicc --showme:libdirs | awk '{print "-L"$1}')"
MPI_LIBS="$(mpicc --showme:libs | sed 's/[^ ]*/-l&/g')"

echo "=== Compiling gpu_memory_bugs.cu with nvcc (-cudart shared) + Open MPI"
# shellcheck disable=SC2086
nvcc -cudart shared -g -lineinfo -Xcompiler -fno-omit-frame-pointer ${MPI_INC} \
    tests/mpi_fixtures/gpu_memory_bugs.cu ${MPI_LIBDIR} ${MPI_LIBS} -o "${W}/gpu_bugs"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    L2="mpirun --oversubscribe -np 2"
else
    L2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
fi

echo "=== 1. WI-082 (--heap): per-device CUDA memory tracking & asymmetric GPU leak report"
./target/debug/mpidbg --start-at hold --agent --hang-timeout 30 --max-time 60 -o "${W}/gpuleak" \
    run --heap -- ${L2} "${W}/gpu_bugs" > "${W}/gpuleak.out" 2>&1
cat "${W}/gpuleak.out"
grep -q "GPU Memory (CUDA" "${W}/gpuleak.out" || { echo "FAIL: missing GPU Memory section"; exit 1; }
grep -q "device 0" "${W}/gpuleak.out" || { echo "FAIL: missing per-device 0 line"; exit 1; }
grep -q "alloc_gpu_field" "${W}/gpuleak.out" || { echo "FAIL: missing host call site alloc_gpu_field"; exit 1; }
grep -q "RANK-ASYMMETRIC GPU LEAK? \[1\]" "${W}/gpuleak.out" || { echo "FAIL: missing rank-1 GPU leak flag"; exit 1; }

echo "=== 2. WI-082 + WI-080 (heap gpu + ptrinfo d_buf): interactive GPU memory & pointer check"
cat > "${W}/gpuptr.dbg" <<'DBG'
break inspect_gpu_ptr
continue
heap gpu
ptrinfo d_buf
quit
DBG
./target/debug/mpidbg --start-at hold --batch -x "${W}/gpuptr.dbg" run --heap -- ${L2} "${W}/gpu_bugs" > "${W}/gpuptr.out" 2>&1
cat "${W}/gpuptr.out"
grep -q "GPU Memory (CUDA" "${W}/gpuptr.out" || { echo "FAIL: heap gpu missing GPU Memory output"; exit 1; }
grep -q "gpu —" "${W}/gpuptr.out" || { echo "FAIL: ptrinfo did not classify d_buf as gpu"; exit 1; }
grep -q "alloc_gpu_field" "${W}/gpuptr.out" || { echo "FAIL: ptrinfo missing GPU host alloc stack"; exit 1; }

echo "=== 3. WI-082 (--gpu-memcheck): compute-sanitizer OOB kernel write aggregated across ranks"
./target/debug/mpidbg --start-at hold --agent --hang-timeout 30 --max-time 60 -o "${W}/gpumem" \
    run --gpu-memcheck -- ${L2} "${W}/gpu_bugs" --oob > "${W}/gpumem.out" 2>&1 || true
cat "${W}/gpumem.out"
grep -q "compute-sanitizer/memcheck" "${W}/gpumem.out" || { echo "FAIL: missing compute-sanitizer/memcheck finding"; exit 1; }
grep -q "Invalid __global__ write" "${W}/gpumem.out" || { echo "FAIL: missing Invalid __global__ write"; exit 1; }
grep -q "oob_write_kernel" "${W}/gpumem.out" || { echo "FAIL: missing oob_write_kernel location"; exit 1; }

echo "=== WI-082 (GPU memory tracking + compute-sanitizer) E2E PASSED ==="
