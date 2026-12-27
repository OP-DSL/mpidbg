#!/usr/bin/env bash
# End-to-end stdio integration test for WI-091 (`mpidbg mcp` JSON-RPC 2.0 server).
# Drives `mpidbg mcp` over stdin/stdout through:
#   1. `initialize` + `tools/list` (verifies all 8 typed tools + schemas)
#   2. `triage_run` on a real 2-rank MPI deadlock (`deadlock_p2p --pair`)
#   3. `triage_run` on a real 2-rank MPI crash (`rank_segfault`)
#   4. Persistent session flow: `session_start` -> `session_exec continue` ->
#      `why_diverged` -> `deadlock` -> `session_status` -> `session_stop`
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
make -C tests/mpi_fixtures cpu
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

python3 - <<'PYEOF'
import json
import os
import shutil
import subprocess
import sys

mpidbg = os.path.abspath("target/debug/mpidbg")
deadlock_bin = os.path.abspath("tests/mpi_fixtures/bin/deadlock_p2p")
segfault_bin = os.path.abspath("tests/mpi_fixtures/bin/rank_segfault")

if shutil.which("mpirun"):
    ver = subprocess.run(["mpirun", "--version"], capture_output=True, text=True).stdout + \
          subprocess.run(["mpirun", "--version"], capture_output=True, text=True).stderr
    if "Open MPI" in ver or "OpenRTE" in ver or "prterun" in ver:
        launch_base = ["mpirun", "--mca", "ras", "^slurm", "--mca", "plm", "isolated", "--oversubscribe", "-np", "2"]
    else:
        launch_base = ["mpirun", "-np", "2"]
else:
    launch_base = ["srun", "--overlap", "--overcommit", "--cpu-bind=none", "-N", "1", "-n", "2"]

proc = subprocess.Popen(
    [mpidbg, "mcp"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
)

req_id = 0
def rpc(method, params=None):
    global req_id
    req_id += 1
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, f"EOF waiting for response to {method}; stderr={proc.stderr.read()}"
    resp = json.loads(line)
    assert resp.get("id") == req_id, f"mismatched id: {resp}"
    assert "error" not in resp, f"JSON-RPC error on {method}: {resp}"
    return resp["result"]

try:
    print("=== 1. MCP initialize + tools/list")
    init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}})
    assert init["serverInfo"]["name"] == "mpidbg", init
    assert init["protocolVersion"] == "2025-06-18", init
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    proc.stdin.flush()

    tl = rpc("tools/list")
    names = [t["name"] for t in tl["tools"]]
    assert names == ["triage_run", "triage_core", "session_start", "session_exec", "session_status", "session_stop", "why_diverged", "deadlock"], names
    for t in tl["tools"]:
        assert t["outputSchema"]["type"] == "object", t
        assert t["outputSchema"]["properties"], t
        assert t["outputSchema"]["required"], t
    print("  ok: 8 typed MCP tools registered with outputSchema")

    print("=== 1b. MCP triage_core on a generated ELF core dump")
    import tempfile, pathlib
    with tempfile.TemporaryDirectory(prefix="mpidbg-mcp-core-") as cdir:
        csrc = pathlib.Path(cdir) / "core_crash.c"
        cexe = pathlib.Path(cdir) / "core_crash"
        ccore = pathlib.Path(cdir) / "core.0"
        csrc.write_text(
            "__attribute__((noinline)) static void mcp_core_crash(void) { volatile int *p = 0; *p = 1; }\n"
            "int main(void) { mcp_core_crash(); return 0; }\n"
        )
        subprocess.check_call([os.environ.get("CC", "cc"), "-g", "-O0", "-fno-omit-frame-pointer", "-o", str(cexe), str(csrc)])
        subprocess.check_call(
            ["gdb", "--batch", "-ex", "run", "-ex", f"generate-core-file {ccore}", str(cexe)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tc = rpc("tools/call", {
            "name": "triage_core",
            "arguments": {"exe": str(cexe), "cores": [str(ccore)], "max_time": 40},
        })
        assert not tc["isError"], tc
        tc_sc = tc["structuredContent"]
        assert tc_sc["schema_version"] == 1, tc_sc
        assert tc_sc["signal"] == "SIGSEGV", tc_sc
        assert "mcp_core_crash" in (tc_sc.get("stack_tree") or "") or "mcp_core_crash" in (tc_sc.get("primary_location") or ""), tc_sc
        print(f"  ok: core triage -> outcome={tc_sc['outcome']}, signal={tc_sc['signal']}, loc={tc_sc['primary_location']}")

    print("=== 2. MCP triage_run on 2-rank MPI hang/deadlock")
    dl = rpc("tools/call", {
        "name": "triage_run",
        "arguments": {
            "launch_argv": launch_base + [deadlock_bin, "--pair"],
            "msgq": True,
            "hang_timeout": 2,
            "max_time": 40,
        },
    })
    assert not dl["isError"], dl
    sc = dl["structuredContent"]
    assert sc["schema_version"] == 1, sc
    assert sc["outcome"] == "suspected_deadlock", sc
    assert sc["primary_location"] and "deadlock_p2p.c" in sc["primary_location"], sc
    assert sc["deadlock_summary"] and "DEADLOCK" in sc["deadlock_summary"], sc
    assert sc["suggested_next_step"], sc
    # Verify text content is also valid JSON matching structuredContent.
    assert json.loads(dl["content"][0]["text"]) == sc
    print(f"  ok: hang triage -> outcome={sc['outcome']}, loc={sc['primary_location']}")

    print("=== 3. MCP triage_run on 2-rank MPI crash (SIGSEGV)")
    cr = rpc("tools/call", {
        "name": "triage_run",
        "arguments": {
            "launch_argv": launch_base + [segfault_bin],
            "msgq": False,
            "hang_timeout": 5,
            "max_time": 40,
        },
    })
    assert not cr["isError"], cr
    sc_cr = cr["structuredContent"]
    assert sc_cr["outcome"] == "fault", sc_cr
    assert sc_cr["signal"] == "SIGSEGV", sc_cr
    assert sc_cr["primary_location"] and "rank_segfault.c" in sc_cr["primary_location"], sc_cr
    assert sc_cr["suggested_next_step"], sc_cr
    print(f"  ok: crash triage -> outcome={sc_cr['outcome']}, signal={sc_cr['signal']}, loc={sc_cr['primary_location']}")

    print("=== 4. MCP persistent session: start -> continue (hang) -> why_diverged -> deadlock -> status -> stop")
    sid = f"mcp_e2e_{os.getpid()}"
    st = rpc("tools/call", {
        "name": "session_start",
        "arguments": {
            "session_id": sid,
            "launch_argv": launch_base + [deadlock_bin, "--pair"],
            "msgq": True,
            "hang_timeout": 2,
        },
    })
    assert not st["isError"] and st["structuredContent"]["ok"], st

    ex = rpc("tools/call", {
        "name": "session_exec",
        "arguments": {"session_id": sid, "command": "continue", "timeout": 10},
    })
    assert not ex["isError"] and ex["structuredContent"]["ok"], ex

    wd = rpc("tools/call", {"name": "why_diverged", "arguments": {"session_id": sid}})
    assert not wd["isError"] and wd["structuredContent"]["ok"], wd
    assert isinstance(wd["structuredContent"]["sites"], list), wd
    assert isinstance(wd["structuredContent"]["divergence_points"], list), wd
    assert wd["structuredContent"]["suggested_next_step"], wd

    dd = rpc("tools/call", {"name": "deadlock", "arguments": {"session_id": sid}})
    assert not dd["isError"] and dd["structuredContent"]["ok"], dd
    assert dd["structuredContent"]["deadlock_summary"] and "DEADLOCK" in dd["structuredContent"]["deadlock_summary"], dd
    assert "why_diverged" in dd["structuredContent"]["suggested_next_step"], dd

    ss = rpc("tools/call", {"name": "session_status", "arguments": {"session_id": sid}})
    assert not ss["isError"] and ss["structuredContent"]["ok"], ss

    sp = rpc("tools/call", {"name": "session_stop", "arguments": {"session_id": sid}})
    assert not sp["isError"] and sp["structuredContent"]["ok"], sp
    print("  ok: persistent MCP session lifecycle passed")

    print("=== 5. arguments are validated (a rejected call runs nothing)")
    bad = rpc("tools/call", {"name": "why_diverged", "arguments": {"session_id": sid, "scope": "[0]; kill"}})
    assert bad["isError"] and "scope" in json.dumps(bad["structuredContent"]), bad
    bad = rpc("tools/call", {"name": "triage_run", "arguments": {"launch_argv": ["mpirun", "-np", 2, "./x"]}})
    assert bad["isError"] and "launch_argv[2]" in json.dumps(bad["structuredContent"]), bad
    bad = rpc("tools/call", {"name": "session_status", "arguments": {"session_id": "../x"}})
    assert bad["isError"], bad
    bad = rpc("tools/call", {"name": "triage_run", "arguments": {"launch_argv": ["true"], "hang_timeout": 0}})
    assert bad["isError"] and "hang_timeout" in json.dumps(bad["structuredContent"]), bad
    bad = rpc("tools/call", {"name": "triage_core", "arguments": {"exe": "/bin/true", "cores": []}})
    assert bad["isError"] and "cores" in json.dumps(bad["structuredContent"]), bad
    # an unknown tool is a protocol error (-32602), not a tool result
    req_id += 1
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}) + "\n")
    proc.stdin.flush()
    resp = json.loads(proc.stdout.readline())
    assert resp.get("error", {}).get("code") == -32602, resp
    # valid JSON that is not a request object is -32600, not a parse error
    proc.stdin.write("[]\n")
    proc.stdin.flush()
    resp = json.loads(proc.stdout.readline())
    assert resp.get("error", {}).get("code") == -32600, resp
    print("  ok: bad scope, argv, session id, minimum, unknown tool and non-request JSON are all rejected")

    print("=== 6. concurrent dispatch and notifications/cancelled")
    import time
    req_id += 1
    slow_id = req_id
    proc.stdin.write(json.dumps({
        "jsonrpc": "2.0",
        "id": slow_id,
        "method": "tools/call",
        "params": {
            "name": "triage_run",
            "arguments": {"launch_argv": ["sleep", "20"], "msgq": False, "hang_timeout": 25, "max_time": 40},
        },
    }) + "\n")
    proc.stdin.flush()
    t0 = time.monotonic()
    ping_res = rpc("ping")
    elapsed = time.monotonic() - t0
    assert ping_res == {} and elapsed < 2.0, f"ping blocked by slow call: {elapsed:.2f}s"
    # Cancel the slow request; no response should be emitted for slow_id.
    proc.stdin.write(json.dumps({
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": {"requestId": slow_id, "reason": "e2e cancel test"},
    }) + "\n")
    proc.stdin.flush()
    time.sleep(0.3)
    assert rpc("ping") == {}
    print(f"  ok: ping returned in {elapsed:.3f}s while slow call was in flight; cancellation handled cleanly")
finally:
    proc.stdin.close()
    proc.wait(timeout=15)

print("=== WI-091 E2E MCP stdio Server PASSED ===")
PYEOF
