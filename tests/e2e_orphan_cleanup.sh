#!/usr/bin/env bash
# Regression: killing the mpidbg front-end must not orphan the launched job or node daemons.
#   ./tests/e2e_orphan_cleanup.sh
set -uo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if command -v mpirun >/dev/null 2>&1; then
    L="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
else
    L="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi
TAG="orphan-$$"
mkfifo "target/${TAG}.fifo"
# Front-end blocks reading commands after the launch (ranks held at _start).
./target/debug/mpidbg --cli run -- $L ./tests/mpi_fixtures/bin/ring_c "${TAG}" < "target/${TAG}.fifo" > "target/${TAG}.out" 2>&1 &
FE=$!
exec 3> "target/${TAG}.fifo"
for i in $(seq 1 60); do grep -q "stopped in _start" "target/${TAG}.out" 2>/dev/null && break; sleep 0.5; done
held=$(pgrep -u "$USER" -fc "bin/ring_c ${TAG}")
daemons=$(pgrep -u "$USER" -fc -- "--node-daemon")
echo "held ranks: ${held}, node daemons: ${daemons}"
kill -9 "${FE}"; exec 3>&-
for i in $(seq 1 30); do
    left=$(pgrep -u "$USER" -fc "bin/ring_c ${TAG}")
    [ "${left}" = "0" ] && break
    sleep 0.5
done
rm -f "target/${TAG}.fifo" "target/${TAG}.out"
if [ "${held}" -ge 4 ] && [ "${left}" = "0" ]; then
    echo "=== orphan cleanup PASSED (ranks gone $((i / 2))s after front-end SIGKILL) ==="
else
    echo "FAIL: held=${held} left=${left}"; pgrep -u "$USER" -fa "bin/ring_c ${TAG}"; exit 1
fi
