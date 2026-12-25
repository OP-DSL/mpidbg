#!/usr/bin/env bash
# End-to-end verification for WI-014 (deep Fortran): every available Fortran compiler.
#   ./tests/e2e_fortran_suite.sh
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set +eu; module load intel/oneapi >/dev/null 2>&1; set -eu
cargo build --bins
./tests/build_fortran_variants.sh
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"
if command -v mpirun >/dev/null 2>&1; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
SRC=tests/mpi_fixtures/fortran_deep.f90
RL=$(grep -n "RELAX_LINE" "${SRC}" | cut -d: -f1)
DL=$(grep -n "DONE_LINE" "${SRC}" | cut -d: -f1)
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-fortran-e2e.XXXXXX")"
trap 'rm -rf "${W}"' EXIT
cat > "${W}/f.dbg" <<DBG
break fortran_deep.f90:${RL}
continue
print a(1,1)
print size(a,1)
print lbound(a,2)
delete 1
trace fortran_deep.f90:${DL} u(2,1), field3(2,-2,3)
break fortran_deep.f90:${DL}
continue
print u(-1,0)
print u(8,5)
print field3(2,-2,3)
print lbound(u,1)
print ubound(u,2)
print shape(field3)
print nx
print label
print pview(1)
stats u(2,1)
tracelog 20
quit
DBG
ran=0
for bin in tests/mpi_fixtures/bin/fortran_deep_*; do
    c="${bin##*_}"
    echo "=== ${c}"
    ./target/debug/mpidbg --batch -x "${W}/f.dbg" run -- ${L4} "${bin}" > "${W}/${c}.out" 2>&1 || { tail -5 "${W}/${c}.out"; exit 1; }
    python3 - "${W}/${c}.out" "${c}" <<'PYEOF'
import sys
out, comp = open(sys.argv[1]).read(), sys.argv[2]
def has(s): return s in out
checks = [
    ("assumed-shape a(1,1) per rank", all(has("[%d]: a(1,1) = %d" % (r, r * 100 + 11)) for r in range(4))),
    ("size(a,1) = 6 (intrinsic, GDB<11 fallback)", has("[0-3]: size(a,1) = 6")),
    ("lbound(a,2) = 1 for assumed shape", has("[0-3]: lbound(a,2) = 1")),
    ("negative-bound u(-1,0) per rank", all(has("[%d]: u(-1,0) = %d" % (r, r * 100 - 10)) for r in range(4))),
    ("upper halo u(8,5) per rank", all(has("[%d]: u(8,5) = %d" % (r, r * 100 + 85)) for r in range(4))),
    ("3D field3(2,-2,3)", all(has("[%d]: field3(2,-2,3) = %s" % (r, r + 0.5)) for r in range(4))),
    ("lbound(u,1) = -1", has("[0-3]: lbound(u,1) = -1")),
    ("ubound(u,2) = 5", has("[0-3]: ubound(u,2) = 5")),
    ("shape(field3) = (3, 4, 3)", has("shape(field3) = (3, 4, 3)")),
    ("module scalar nx", has("[0-3]: nx = 6")),
    ("module string label", has("[0-3]: label = 'halo-exchange")),
    ("stats u(2,1): NaN on rank 3", has("NaN!  [3] (1 rank(s))") and has("min=2.100000e1 (r0)")),
    ("sparkline on Fortran element", "u(2,1): " in out and "!" in out.split("u(2,1): ", 1)[1].split("\n", 1)[0]),
    ("tracepoint on Fortran element u(2,1)", has("u(2,1)=21, field3(2,-2,3)=0.5")),
]
if comp != "nvfortran":  # nvfortran pointer-to-section DWARF is mis-read by GDB (documented)
    checks.append(("pointer slice pview(1) per rank", all(has("[%d]: pview(1) = %d" % (r, 2 * r)) for r in range(4))))
bad = [n for n, ok in checks if not ok]
for n, ok in checks:
    print(("  ok: " if ok else "  FAIL: ") + n)
if bad:
    print(out[-3000:])
    sys.exit(1)
PYEOF
    ran=$((ran + 1))
done
[ "${ran}" -ge 1 ] || { echo "FAIL: no Fortran compiler variants built"; exit 1; }
echo "=== WI-014 E2E Fortran Suite PASSED (${ran} compiler(s)) ==="
