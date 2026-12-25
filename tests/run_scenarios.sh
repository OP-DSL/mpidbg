#!/usr/bin/env bash
# Scenario suite: small MPI apps with a known bug, each with a `.scn` file that scripts a debugging
# session and states the behaviour mpidbg must show. See tests/scenarios/README.md.
#   ./tests/run_scenarios.sh [-v] [name ...]
# .scn directives (one per line, `#` comments):
#   gpu: cuda         GPU scenario (CUDA via nvcc or HIP via hipcc; skipped without a GPU toolchain)
#   expect@cuda: / expect@hip: / expect@ompi: / expect@hydra: / expect-re@...: ...   assertion for one GPU vendor or
#                     one launcher family (Open MPI `ompi`, MPICH/Intel `hydra`, Cray/Slurm `slurm`) only
#   arch: x86_64      run on this machine type only (`uname -m`), else skipped
#   ranks: N          number of ranks (default 4)
#   flags: --msgq     extra `run` flags
#   cmd: <command>    debugger command; prefix `-` to tolerate an error
#   expect: text      output must contain text      refuse: text   output must not contain text
#   expect-re: regex  output must match (grep -E)
#   max-seconds: N    the whole session must finish within N seconds (default 90)
set -uo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VERBOSE=0; [ "${1:-}" = "-v" ] && { VERBOSE=1; shift; }
BUILD_ONLY=0; [ "${1:-}" = "--build-only" ] && { BUILD_ONLY=1; shift; }   # compile into target/scenario-bin and stop

cargo build --bins 2>&1 | tail -1
MPICC_BIN="mpicc"; [ -n "${CRAYPE_VERSION:-}" ] && MPICC_BIN="cc"
OUT=target/scenario-bin; mkdir -p "${OUT}"
W="$(mktemp -d "${PWD}/target/mpidbg-scn.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT

launcher() {  # $1 = ranks. Override with MPIDBG_LAUNCHER="mpiexec -n" (the rank count is appended).
    if [ -n "${MPIDBG_LAUNCHER:-}" ]; then
        echo "${MPIDBG_LAUNCHER} $1"
    elif command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "open mpi|open-rte"; then
        echo "mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np $1"   # Open MPI
    elif command -v mpiexec >/dev/null 2>&1; then
        echo "mpiexec -n $1"                                                       # MPICH / Intel MPI (Hydra)
    else
        echo "srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n $1"   # Cray: no mpirun
    fi
}

# Which launcher family is in use; `expect@ompi:` / `@hydra:` / `@slurm:` lines apply to one family only.
if [ -n "${MPIDBG_LAUNCHER:-}" ]; then MPIIMPL="${MPIDBG_MPI_IMPL:-custom}"
elif command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qiE "open mpi|open-rte"; then MPIIMPL=ompi
elif command -v mpiexec >/dev/null 2>&1; then MPIIMPL=hydra
else MPIIMPL=slurm; fi

if [ $# -gt 0 ]; then names=("$@"); else names=($(cd tests/scenarios && ls *.scn | sed 's/\.scn$//')); fi
pass=0; fail=0; failed=()
for name in "${names[@]}"; do
    scn="tests/scenarios/${name}.scn"; src="tests/scenarios/${name}.c"
    [ -f "${src}" ] || src="tests/scenarios/${name}.cu"
    [ -f "${scn}" ] && [ -f "${src}" ] || { echo "SKIP ${name}: missing .scn/.c/.cu"; continue; }
    arch="$(sed -n 's/^arch:[[:space:]]*//p' "${scn}")"
    if [ -n "${arch}" ] && [ "${arch}" != "$(uname -m)" ]; then echo "SKIP ${name}: ${arch} only"; continue; fi
    vendor=""
    if [ "${src##*.}" = cu ]; then
        # GPU scenario: CUDA (nvcc + NVIDIA GPU) or HIP (hipcc/`CC -x hip` + AMD GPU); run under a GPU allocation.
        if command -v nvcc >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then vendor=cuda
        elif command -v hipcc >/dev/null 2>&1 && command -v rocgdb >/dev/null 2>&1 && ls /dev/kfd >/dev/null 2>&1; then vendor=hip
        else
            echo "SKIP ${name}: no GPU toolchain here"; continue
        fi
        if [ "${vendor}" = cuda ]; then
            # Some GPU nodes lack the gcc that the Open MPI wrapper was configured with: fall back to the system g++.
            cxx="$(${MPICXX_BIN:-mpicxx} --showme:command 2>/dev/null)"
            if [ -n "${cxx}" ] && ! command -v "${cxx}" >/dev/null 2>&1; then export OMPI_CXX=g++; fi
            nvcc -ccbin "${MPICXX_BIN:-mpicxx}" -g -G -O0 -Xcompiler -fno-omit-frame-pointer -o "${OUT}/${name}" "${src}" \
                || { echo "FAIL ${name}: nvcc compile"; fail=$((fail+1)); failed+=("${name}"); continue; }
        else
            ROCM_PATH="${ROCM_PATH:-$(dirname "$(dirname "$(readlink -f "$(command -v hipcc)")")")}"
            # NB: no MPICH_GPU_SUPPORT_ENABLED: scenarios use host buffers only (GTL is not linked).
            CC -x hip -g -O0 --offload-arch="${HIP_ARCH:-gfx90a}" -o "${OUT}/${name}" "${src}" \
                -L"${ROCM_PATH}/lib" -lamdhip64 2>/dev/null \
                || { echo "FAIL ${name}: hip compile"; fail=$((fail+1)); failed+=("${name}"); continue; }
        fi
    else
        ${MPICC_BIN} -g -O0 -fno-omit-frame-pointer -o "${OUT}/${name}" "${src}" -lm || { echo "FAIL ${name}: compile"; fail=$((fail+1)); failed+=("${name}"); continue; }
    fi
    [ "${BUILD_ONLY}" = 1 ] && continue
    ranks=4; flags=""; maxs=90
    cmds=(); expects=()
    while IFS= read -r line; do
        line="${line%%#*}"; line="$(echo "${line}" | sed 's/[[:space:]]*$//')"
        [ -z "${line}" ] && continue
        key="${line%%:*}"; val="$(echo "${line#*:}" | sed 's/^[[:space:]]*//')"
        # `expect@cuda:` / `expect@hip:` apply to one GPU vendor only.
        case "${key}" in *@*) tag="${key#*@}"; [ "${tag}" = "${vendor}" ] || [ "${tag}" = "${MPIIMPL}" ] || continue; key="${key%@*}" ;; esac
        case "${key}" in
            gpu|arch) ;;
            ranks) ranks="${val}" ;;
            flags) flags="${val}" ;;
            max-seconds) maxs="${val}" ;;
            cmd) cmds+=("${val}") ;;
            expect|expect-re|refuse) expects+=("${key}:${val}") ;;
            *) echo "WARN ${name}: unknown directive '${key}'" ;;
        esac
    done < "${scn}"
    {
        echo "set wait-timeout 8"
        echo "run ${flags} $(launcher "${ranks}") ${OUT}/${name}"
        for c in "${cmds[@]}"; do echo "${c}"; done
        echo "-kill"; echo "quit"
    } > "${W}/${name}.dbg"
    start=$(date +%s)
    timeout "${maxs}" ./target/debug/mpidbg --batch -x "${W}/${name}.dbg" > "${W}/${name}.out" 2>&1
    rc=$?; elapsed=$(( $(date +%s) - start ))
    problems=()
    [ "${rc}" -eq 124 ] && problems+=("timed out after ${maxs}s")
    [ "${rc}" -ne 0 ] && [ "${rc}" -ne 124 ] && problems+=("mpidbg exited ${rc}")
    for e in "${expects[@]}"; do
        kind="${e%%:*}"; text="${e#*:}"
        case "${kind}" in
            expect)    grep -Fq -- "${text}" "${W}/${name}.out" || problems+=("missing: ${text}") ;;
            expect-re) grep -Eq -- "${text}" "${W}/${name}.out" || problems+=("no match: ${text}") ;;
            refuse)    ! grep -Fq -- "${text}" "${W}/${name}.out" || problems+=("unexpected: ${text}") ;;
        esac
    done
    if [ "${#problems[@]}" -eq 0 ]; then
        echo "PASS ${name} (${elapsed}s)"; pass=$((pass+1))
        [ "${VERBOSE}" = 1 ] && sed 's/^/    | /' "${W}/${name}.out"
    else
        echo "FAIL ${name} (${elapsed}s)"; fail=$((fail+1)); failed+=("${name}")
        for p in "${problems[@]}"; do echo "    - ${p}"; done
        sed 's/^/    | /' "${W}/${name}.out" | tail -40
    fi
done
echo "scenarios: ${pass} passed, ${fail} failed${failed:+ (${failed[*]})}"
[ "${fail}" -eq 0 ]
