#!/usr/bin/env bash
# End-to-end stdio integration test for WI-095 (`mpidbg dap` Debug Adapter Protocol server).
# Drives `mpidbg dap` over Content-Length-framed stdin/stdout through:
#   1. Session 1 (`rank_outlier` x4, `--outlier-rank 2 --spike`):
#      initialize -> launch -> setBreakpoints -> configurationDone -> stopped ->
#      threads -> stackTrace -> scopes -> variables (Locals + Collapsed Locals) ->
#      evaluate (hover + repl) -> mpidbg/stackTree -> mpidbg/sparklines ->
#      mpidbg/focus -> next (singleThread) -> disconnect
#   2. Session 2 (`deadlock_p2p --pair` x2, `msgq: true`):
#      initialize -> launch -> configurationDone -> pause -> stopped ->
#      mpidbg/messageQueues (verifies cycle + deadlocked ranks [0-1]) -> disconnect
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

python3 - <<'PYEOF'
import json
import os
import select
import shutil
import subprocess
import sys
import time

mpidbg = os.path.abspath("target/debug/mpidbg")
outlier_bin = os.path.abspath("tests/mpi_fixtures/bin/rank_outlier")
outlier_src = os.path.abspath("tests/mpi_fixtures/rank_outlier.c")
deadlock_bin = os.path.abspath("tests/mpi_fixtures/bin/deadlock_p2p")

# Locate the MPI_Reduce line dynamically so minor fixture edits cannot break the test.
reduce_line = None
with open(outlier_src, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f, start=1):
        if "MPI_Reduce(" in line:
            reduce_line = idx
            break
assert reduce_line is not None, "could not find MPI_Reduce line in rank_outlier.c"

if shutil.which("mpirun"):
    ver = (
        subprocess.run(["mpirun", "--version"], capture_output=True, text=True).stdout
        + subprocess.run(["mpirun", "--version"], capture_output=True, text=True).stderr
    )
    if "Open MPI" in ver or "OpenRTE" in ver or "prterun" in ver:
        base_4 = ["mpirun", "--mca", "ras", "^slurm", "--mca", "plm", "isolated", "--oversubscribe", "-np", "4"]
        base_2 = ["mpirun", "--mca", "ras", "^slurm", "--mca", "plm", "isolated", "--oversubscribe", "-np", "2"]
    else:
        base_4 = ["mpirun", "-np", "4"]
        base_2 = ["mpirun", "-np", "2"]
else:
    base_4 = ["srun", "--overlap", "--overcommit", "--cpu-bind=none", "-N", "1", "-n", "4"]
    base_2 = ["srun", "--overlap", "--overcommit", "--cpu-bind=none", "-N", "1", "-n", "2"]


class DapClient:
    def __init__(self):
        self.proc = subprocess.Popen(
            [mpidbg, "dap"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.seq = 0
        self.events = []

    def send(self, command, arguments=None):
        self.seq += 1
        msg = {"seq": self.seq, "type": "request", "command": command}
        if arguments is not None:
            msg["arguments"] = arguments
        body = json.dumps(msg).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()
        return self.seq

    def read_msg(self):
        headers = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr = self.proc.stderr.read().decode("utf-8", "replace")
                raise AssertionError(f"EOF from mpidbg dap; stderr={stderr}")
            text = line.decode("ascii").strip()
            if not text:
                break
            if ":" in text:
                k, v = text.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers["content-length"])
        payload = self.proc.stdout.read(length)
        assert len(payload) == length, f"short DAP read: {len(payload)} < {length}"
        return json.loads(payload.decode("utf-8"))

    def request(self, command, arguments=None):
        req_seq = self.send(command, arguments)
        while True:
            msg = self.read_msg()
            if msg["type"] == "event":
                self.events.append(msg)
                continue
            if msg["type"] == "response" and msg["request_seq"] == req_seq:
                assert msg["success"], f"DAP {command} failed: {msg}"
                return msg.get("body") or {}

    def wait_event(self, event_name, predicate=None):
        for i, ev in enumerate(self.events):
            if ev["event"] == event_name and (predicate is None or predicate(ev)):
                return self.events.pop(i)
        while True:
            msg = self.read_msg()
            if msg["type"] == "event":
                if msg["event"] == event_name and (predicate is None or predicate(msg)):
                    return msg
                self.events.append(msg)
            else:
                raise AssertionError(f"unexpected non-event while waiting for {event_name}: {msg}")

    def wait_event_timeout(self, event_name, predicate=None, timeout_s=5.0):
        for i, ev in enumerate(self.events):
            if ev["event"] == event_name and (predicate is None or predicate(ev)):
                return self.events.pop(i)
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise AssertionError(f"timed out waiting for DAP event {event_name}; seen={self.events}")
            ready, _, _ = select.select([self.proc.stdout], [], [], rem)
            if not ready:
                raise AssertionError(f"timed out waiting for DAP event {event_name}; seen={self.events}")
            msg = self.read_msg()
            if msg["type"] == "event":
                if msg["event"] == event_name and (predicate is None or predicate(msg)):
                    return msg
                self.events.append(msg)
            else:
                raise AssertionError(f"unexpected non-event while waiting for {event_name}: {msg}")

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait(timeout=30)
        stderr = self.proc.stderr.read().decode("utf-8", "replace")
        assert rc == 0, f"mpidbg dap exited with {rc}; stderr={stderr}"


print("=== DAP Session 1: rank_outlier (4 ranks) ===")
c = DapClient()
caps = c.request("initialize", {"adapterID": "mpidbg"})
assert caps["supportsConfigurationDoneRequest"] is True
assert caps["supportsDisassembleRequest"] is True
c.wait_event("initialized")

c.request(
    "launch",
    {
        "command": base_4 + [outlier_bin, "--outlier-rank", "2", "--spike"],
        "cwd": os.getcwd(),
        "stopOnEntry": False,
    },
)
bp_body = c.request(
    "setBreakpoints",
    {
        "source": {"path": outlier_src},
        "breakpoints": [{"line": reduce_line}],
    },
)
assert bp_body["breakpoints"][0]["verified"] is True, f"breakpoint not verified: {bp_body}"
c.request("configurationDone")

stopped = c.wait_event("stopped")
assert stopped["body"]["reason"] == "breakpoint", f"expected breakpoint stop: {stopped}"

threads = c.request("threads")["threads"]
assert len(threads) == 4, f"expected 4 threads, got {threads}"
assert [t["id"] for t in threads] == [1, 2, 3, 4], f"unexpected thread ids: {threads}"

stack = c.request("stackTrace", {"threadId": 1, "levels": 16})
frames = stack["stackFrames"]
assert frames, f"empty stackTrace: {stack}"
assert frames[0]["name"] == "main", f"unexpected top frame: {frames[0]}"
assert frames[0]["line"] == reduce_line, f"expected line {reduce_line}, got {frames[0]}"

scopes = c.request("scopes", {"frameId": frames[0]["id"]})["scopes"]
assert len(scopes) == 3, f"expected 3 scopes, got {scopes}"
locals_ref = scopes[0]["variablesReference"]
collapsed_ref = scopes[1]["variablesReference"]

rank_vars = {v["name"]: v["value"] for v in c.request("variables", {"variablesReference": locals_ref})["variables"]}
assert rank_vars.get("rank") == "0", f"expected rank == 0 on thread 1: {rank_vars}"
assert rank_vars.get("outlier_rank") == "2", f"expected outlier_rank == 2: {rank_vars}"

collapsed_vars = {v["name"]: v for v in c.request("variables", {"variablesReference": collapsed_ref})["variables"]}
assert "rank" in collapsed_vars and collapsed_vars["rank"]["variablesReference"] > 0, f"rank should be divergent: {collapsed_vars}"
assert "residual" in collapsed_vars and collapsed_vars["residual"]["variablesReference"] > 0, f"residual should be divergent: {collapsed_vars}"

hover = c.request("evaluate", {"expression": "rank", "frameId": frames[0]["id"], "context": "hover"})
assert hover["result"].strip() == "0", f"unexpected hover result: {hover}"
repl = c.request("evaluate", {"expression": "ranks", "context": "repl"})
assert "4" in repl["result"] or "[0-3]" in repl["result"], f"unexpected repl result: {repl}"

st = c.request("mpidbg/stackTree", {"maxDepth": 16})
assert st["active"] is True and st["worldSize"] == 4, f"unexpected stackTree: {st}"
assert any(n["func"] == "main" for n in st["nodes"]), f"main missing in stackTree: {st}"
assert sum(n["stoppedCount"] for n in st["nodes"]) == 4, f"expected 4 stopped ranks in tree: {st}"

sp = c.request("mpidbg/sparklines", {"expressions": ["residual"], "bins": 16})
assert len(sp["entries"]) == 1, f"expected 1 sparkline entry: {sp}"
entry = sp["entries"][0]
assert entry["outlierRanks"] == "[2]", f"expected outlier [2], got {entry}"
assert entry["maxRank"] == 2, f"expected maxRank 2, got {entry}"
assert entry["sparkline"], f"expected non-empty sparkline: {entry}"

foc = c.request("mpidbg/focus", {"expr": "[2]"})
assert foc["focusedRanks"] == "[2]" and foc["count"] == 1, f"unexpected focus: {foc}"

c.request("next", {"threadId": 3, "singleThread": True})
step_ev = c.wait_event("stopped")
assert step_ev["body"]["reason"] == "step", f"expected step stop: {step_ev}"
st_after = c.request("stackTrace", {"threadId": 3, "levels": 8})["stackFrames"]
assert st_after[0]["line"] > reduce_line, f"expected line > {reduce_line} after next, got {st_after[0]}"

c.request("disconnect", {"terminateDebuggee": True})
c.close()
print("PASS: DAP Session 1")

print("=== DAP Session 2: deadlock_p2p (2 ranks, msgq) ===")
c2 = DapClient()
c2.request("initialize", {"adapterID": "mpidbg"})
c2.wait_event("initialized")
c2.request(
    "launch",
    {
        "command": base_2 + [deadlock_bin, "--pair"],
        "cwd": os.getcwd(),
        "msgq": True,
        "stopOnEntry": False,
    },
)
c2.request("configurationDone")
time.sleep(1.5)
c2.request("pause", {"threadId": 1})
paused = c2.wait_event("stopped")
assert paused["body"]["reason"] in ("pause", "exception", "breakpoint", "step"), f"unexpected stop: {paused}"

mq = c2.request("mpidbg/messageQueues", {})
assert mq["enabled"] is True, f"expected msgq enabled: {mq}"
assert mq["hasDeadlock"] is True, f"expected deadlock detected: {mq}"
assert mq["deadlockedRanks"] == "[0-1]", f"expected deadlockedRanks [0-1]: {mq}"
assert len(mq["cycles"]) >= 1, f"expected at least 1 wait-for cycle: {mq}"
cycle_ranks = {e["from"] for e in mq["cycles"][0]} | {e["to"] for e in mq["cycles"][0]}
assert cycle_ranks == {0, 1}, f"expected cycle over ranks {{0, 1}}, got {cycle_ranks}: {mq}"

c2.request("disconnect", {"terminateDebuggee": True})
c2.close()
print("PASS: DAP Session 2")

print("=== DAP Session 3: live printf streaming while stepping (2 ranks, no fflush) ===")
live_src = os.path.join(os.environ["TMPDIR"], "dap_live_printf.c")
live_bin = os.path.join(os.environ["TMPDIR"], "dap_live_printf")
with open(live_src, "w", encoding="utf-8") as f:
    f.write(
        "#include <mpi.h>\n"
        "#include <stdio.h>\n"
        "int main(int argc, char **argv) {\n"
        "    int rank = 0;\n"
        "    MPI_Init(&argc, &argv);\n"
        "    MPI_Comm_rank(MPI_COMM_WORLD, &rank);\n"
        "    if (rank == 0) {\n"
        "        printf(\"live-step-line rank=%d\\n\", rank);\n"
        "    }\n"
        "    MPI_Barrier(MPI_COMM_WORLD);\n"
        "    MPI_Finalize();\n"
        "    return 0;\n"
        "}\n"
    )
subprocess.run(
    ["mpicc", "-g", "-O0", "-fno-omit-frame-pointer", "-o", live_bin, live_src],
    check=True,
)
with open(live_src, "r", encoding="utf-8") as f:
    printf_line = next(i for i, l in enumerate(f, start=1) if "live-step-line" in l)

c3 = DapClient()
c3.request("initialize", {"adapterID": "mpidbg"})
c3.wait_event("initialized")
c3.request(
    "launch",
    {
        "command": base_2 + [live_bin],
        "cwd": os.getcwd(),
        "stopOnEntry": False,
    },
)
bp3 = c3.request(
    "setBreakpoints",
    {"source": {"path": live_src}, "breakpoints": [{"line": printf_line}]},
)
assert bp3["breakpoints"][0]["verified"] is True, f"printf bp not verified: {bp3}"
c3.request("configurationDone")
st3 = c3.wait_event("stopped")
assert st3["body"]["reason"] == "breakpoint", f"expected breakpoint stop: {st3}"
c3.request("next", {"threadId": 1, "singleThread": True})
step3 = c3.wait_event("stopped")
assert step3["body"]["reason"] == "step", f"expected step stop: {step3}"
out_ev = c3.wait_event_timeout(
    "output",
    predicate=lambda ev: ev["body"].get("category") == "stdout"
    and "live-step-line rank=0" in ev["body"].get("output", ""),
    timeout_s=5.0,
)
assert "live-step-line rank=0" in out_ev["body"]["output"], f"unexpected output event: {out_ev}"
c3.request("disconnect", {"terminateDebuggee": True})
c3.close()
print("PASS: DAP Session 3")
print("=== WI-095 E2E DAP Integration Test PASSED ===")
PYEOF
