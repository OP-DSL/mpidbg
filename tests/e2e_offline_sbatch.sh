#!/usr/bin/env bash
# End-to-end verification for WI-013 (`--offline` unattended sbatch debugging + logbook).
# Runs on the LOGIN node: submits ONE bounded batch job (no TTY) running four offline scenarios,
# waits for it, then validates the JSON logbooks and the self-contained HTML.
#   ./tests/e2e_offline_sbatch.sh
# Env: MPIDBG_SBATCH_ARGS (default: "-p cpu -N 1 -n 1 -c 8 -t 00:10:00").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu

W="${PWD}/target/offline-e2e"
rm -rf "${W}" && mkdir -p "${W}"
TL=$(grep -n "TRACE_LINE" tests/mpi_fixtures/action_points.c | cut -d: -f1)
printf 'trace action_points.c:%s i, val\n' "${TL}" > "${W}/trace.dbg"

cat > "${W}/job.sh" <<EOF
#!/usr/bin/env bash
set -u
cd "${PWD}"
export TMPDIR="${PWD}/target/tmp"; mkdir -p "\${TMPDIR}"
if command -v mpirun >/dev/null 2>&1; then
    L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
    L8="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 8"
else
    L4="srun --overlap --overcommit --cpu-bind=none \${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
    L8="srun --overlap --overcommit --cpu-bind=none \${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 8"
fi
M=./target/debug/mpidbg
B=./tests/mpi_fixtures/bin
tty >/dev/null 2>&1 && echo "UNEXPECTED: a TTY is attached" || echo "no TTY attached (as required)"
\$M --offline -o ${W}/trace  -x ${W}/trace.dbg --hang-timeout 20 run -- \$L4 \$B/action_points --iters 20 --work 1000
\$M --offline -o ${W}/fault  --hang-timeout 20 run -- \$L8 \$B/rank_segfault 5
\$M --offline -o ${W}/ring   --hang-timeout 6  run -- \$L4 \$B/deadlock_p2p --timeout 60
\$M --offline -o ${W}/diverg --hang-timeout 6 --sample-interval 2 run -- \$L4 \$B/deadlock_p2p --divergent --timeout 60
EOF
chmod +x "${W}/job.sh"

SB_ARGS="${MPIDBG_SBATCH_ARGS:--p cpu -N 1 -n 1 -c 8 -t 00:10:00}"
echo "=== submitting: sbatch --wait ${SB_ARGS} ${W}/job.sh"
# shellcheck disable=SC2086
sbatch --wait ${SB_ARGS} -o "${W}/job.out" -e "${W}/job.err" "${W}/job.sh" || true
cat "${W}/job.out"

python3 - "${W}" <<'PYEOF'
import json, os, sys
w = sys.argv[1]
def load(n):
    with open(os.path.join(w, n + ".json")) as f:
        return json.load(f)
def html(n):
    with open(os.path.join(w, n + ".html")) as f:
        return f.read()
ok = True
def check(cond, msg):
    global ok
    print(("  ok: " if cond else "  FAIL: ") + msg)
    ok = ok and cond

t = load("trace")
check(t["outcome"] == "completed", "trace run completed (%s)" % t["outcome"])
series = t["tracepoints"][0] if t["tracepoints"] else {"records": []}
iters = set()
for r in series["records"]:
    for kv in r["values"].split(", "):
        if kv.startswith("i="):
            iters.add(int(kv[2:]))
check(iters == set(range(20)), "tracepoint series covers i=0..19 (%d records)" % len(series["records"]))
check("<svg class=\"spark\"" in html("trace"), "HTML has an inline sparkline for the trace series")

f = load("fault")
rc = f.get("root_cause") or {}
check(f["outcome"] == "fault", "fault run outcome=fault")
check(rc.get("ranks") == "[5]", "fault root cause ranks [5] (%s)" % rc.get("ranks"))
check("compute_flux_cell (rank_segfault.c:9)" in (rc.get("location") or ""), "exact fault location (%s)" % rc.get("location"))
check((rc.get("signal") or "").startswith("SIG"), "fault signal recorded (%s)" % rc.get("signal"))

r = load("ring")
rc = r.get("root_cause") or {}
check(r["outcome"] == "suspected_deadlock", "ring run outcome=suspected_deadlock (%s)" % r["outcome"])
check("MPI_Ssend" in rc.get("summary", "") and "deadlock_ssend_ring" in rc.get("summary", ""), "ring root cause names MPI_Ssend from deadlock_ssend_ring: %s" % rc.get("summary"))
check("wait-for cycle 0 -> 1 -> 2 -> 3 -> 0" in rc.get("summary", "") and rc.get("ranks") == "[0-3]", "ring root cause names the message-queue wait-for cycle (WI-011)")

d = load("diverg")
rc = d.get("root_cause") or {}
check(d["outcome"] == "suspected_deadlock", "divergent run outcome=suspected_deadlock")
check("[3] never reached" in rc.get("summary", ""), "divergent root cause isolates rank 3: %s" % rc.get("summary"))
check(any("divergent_boundary_loop" in x or "usleep" in x for x in rc.get("details", [])) or "divergent_boundary_loop" in rc.get("stack_tree", ""), "rank 3 shown spinning outside MPI")
check(any(s["reason"] == "periodic" for s in d["stack_snapshots"]), "periodic stack snapshots recorded")

for n in ("trace", "fault", "ring", "diverg"):
    h = html(n)
    check("<script" not in h and "http://" not in h and "https://" not in h, "%s.html is self-contained" % n)
sys.exit(0 if ok else 1)
PYEOF
echo "=== WI-013 E2E Offline sbatch Logbook PASSED ==="
