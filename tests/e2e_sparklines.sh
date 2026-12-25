#!/usr/bin/env bash
# End-to-end verification for WI-010 (in-tree cross-rank statistics, outliers & TUI sparklines).
#   ./tests/e2e_sparklines.sh
# Suites 1-2: CLI `stats` / `outliers` on 16 ranks where rank 11 injects NaN / a 1e9 spike.
# Suite 3: TUI Locals badge + one-keystroke `$outliers` focus (pty-driven).
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu

if [ -n "${MPIDBG_E2E_LAUNCH16:-}" ]; then
    LAUNCH16="${MPIDBG_E2E_LAUNCH16}"
elif command -v mpirun >/dev/null 2>&1; then
    LAUNCH16="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 16"
else
    LAUNCH16="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 16"
fi
export LAUNCH16
BIN=./tests/mpi_fixtures/bin/rank_outlier
W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-spark-e2e.XXXXXX")"
trap 'rm -rf "${W}"' EXIT

cat > "${W}/nan.dbg" <<'EOF'
break rank_outlier.c:37
continue
stats residual
outliers residual
viewset $outliers
ranks
quit
EOF

echo "=== Suite 1: NaN injected on rank 11"
./target/debug/mpidbg --batch -x "${W}/nan.dbg" run -- ${LAUNCH16} ${BIN} --outlier-rank 11 | tee "${W}/nan.out"
grep -Fq "NaN!  [11] (1 rank(s))" "${W}/nan.out"
grep -Fq "n=15" "${W}/nan.out"
grep -Fq "outliers: [11]" "${W}/nan.out"
grep -Fq "Defined \$outliers = [11] (1 rank(s)); focused \$outliers" "${W}/nan.out"
grep -Eq "^residual: .*!" "${W}/nan.out"
grep -Fq "Focus: \$outliers [11]" "${W}/nan.out"

echo "=== Suite 2: 1e9 spike on rank 11 (>3 sigma)"
./target/debug/mpidbg --batch -x "${W}/nan.dbg" run -- ${LAUNCH16} ${BIN} --outlier-rank 11 --spike | tee "${W}/spike.out"
grep -Eq "max=1\.0000[0-9]*e9 \(r11\)" "${W}/spike.out"
grep -Fq ">3σ  [11]" "${W}/spike.out"
grep -Fq "Defined \$outliers = [11]" "${W}/spike.out"
if grep -Fq "NaN!" "${W}/spike.out"; then echo "FAIL: spike run reported NaN"; exit 1; fi

echo "=== Suite 3: TUI Locals badge + one-keystroke \$outliers"
python3 -u tests/e2e_sparklines_tui.py ./target/debug/mpidbg "${BIN}" 11

if [ "${SLURM_JOB_NUM_NODES:-1}" -ge 2 ] && command -v srun >/dev/null 2>&1; then
    echo "=== Suite 4: 2-node srun (stats reduced across 2 node daemons in-tree)"
    printf 'break rank_outlier.c:37\ncontinue\nranks\noutliers residual\nquit\n' > "${W}/two.dbg"
    ./target/debug/mpidbg --batch -x "${W}/two.dbg" run -- \
        srun --overlap --overcommit --cpu-bind=none -N 2 -n 16 -t 00:02:00 ${BIN} --outlier-rank 11 | tee "${W}/two.out"
    grep -Eq "^Nodes: 2 " "${W}/two.out"
    grep -Fq "NaN!  [11] (1 rank(s))" "${W}/two.out"
    grep -Fq "n=15" "${W}/two.out"
    grep -Fq "Defined \$outliers = [11]" "${W}/two.out"
else
    echo "=== Suite 4 skipped (needs a >= 2-node allocation)"
fi

echo "=== WI-010 E2E Sparkline & Outlier Suites PASSED ==="
