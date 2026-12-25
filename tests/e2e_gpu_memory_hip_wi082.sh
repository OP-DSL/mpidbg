#!/usr/bin/env bash
# End-to-end verification for WI-082 / WI-106 on a real AMD ROCm/HIP GPU node (e.g. LUMI dev-g).
# Inside a 2-task GPU allocation (`module load craype-accel-amd-gfx90a rocm`):
#   1. `--heap`: hipMalloc/hipHostMalloc/hipFree/hipHostFree/hipFreeHost per-device & host-site tracking + exit GPU leak report
#   2. `heap gpu` & `ptrinfo d_buf`: live HIP GPU device pointer classification with host allocation stack
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v hipcc >/dev/null 2>&1; then
    echo "SKIP: hipcc not in PATH"
    exit 0
fi

ROCM_PATH="${ROCM_PATH:-$(dirname "$(dirname "$(readlink -f "$(command -v hipcc)")")")}"
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-wi082-hip.XXXXXX")"
trap 'rm -rf "${W}" 2>/dev/null || true' EXIT

echo "=== Compiling gpu_memory_bugs_hip.hip with CrayPE CC -x hip (-lamdhip64)"
CC -x hip -g -O0 -fno-omit-frame-pointer --offload-arch="${HIP_ARCH:-gfx90a}" \
    -o "${W}/hip_gpu_bugs" tests/mpi_fixtures/gpu_memory_bugs_hip.hip \
    -L"${ROCM_PATH}/lib" -lamdhip64

L2="${LAUNCH2:-srun --overlap --overcommit -n 2 --gpus-per-node=2 ${MPIDBG_GPU_SRUN_EXTRA:-}}"

echo "=== 1. WI-082 (--heap): per-device HIP memory tracking & asymmetric GPU leak report"
./target/debug/mpidbg --start-at hold --agent --hang-timeout 30 --max-time 90 -o "${W}/hipleak" \
    run --heap -- ${L2} "${W}/hip_gpu_bugs" > "${W}/hipleak.out" 2>&1
cat "${W}/hipleak.out"
grep -q "GPU Memory (HIP" "${W}/hipleak.out" || { echo "FAIL: missing GPU Memory (HIP) section"; exit 1; }
grep -q "alloc_hip_field" "${W}/hipleak.out" || { echo "FAIL: missing host call site alloc_hip_field"; exit 1; }
grep -q "RANK-ASYMMETRIC GPU LEAK? \[1\]" "${W}/hipleak.out" || { echo "FAIL: missing rank-1 GPU leak flag"; exit 1; }

echo "=== 2. WI-082 + WI-080 (heap gpu + ptrinfo d_buf): interactive HIP GPU memory & pointer check"
cat > "${W}/hipptr.dbg" <<'DBG'
break inspect_hip_ptr
continue
heap gpu
ptrinfo d_buf
quit
DBG
./target/debug/mpidbg --start-at hold --batch -x "${W}/hipptr.dbg" run --heap -- ${L2} "${W}/hip_gpu_bugs" > "${W}/hipptr.out" 2>&1
cat "${W}/hipptr.out"
grep -q "GPU Memory (HIP" "${W}/hipptr.out" || { echo "FAIL: heap gpu missing GPU Memory (HIP) output"; exit 1; }
grep -q "gpu —" "${W}/hipptr.out" || { echo "FAIL: ptrinfo did not classify d_buf as gpu"; exit 1; }
grep -q "alloc_hip_field" "${W}/hipptr.out" || { echo "FAIL: ptrinfo missing HIP host alloc stack"; exit 1; }

echo "=== WI-082 (HIP GPU memory tracking on AMD ROCm) E2E PASSED ==="
