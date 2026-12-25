#!/usr/bin/env python3
"""WI-010 TUI E2E: NaN/outlier badge in Locals and one-keystroke `$outliers` focus (stdlib only).

Usage: e2e_sparklines_tui.py <mpidbg-binary> <rank_outlier-binary> <outlier-rank>
Launcher from $LAUNCH16 (default Open MPI `mpirun ... -np 16`).
"""

import fcntl
import os
import pty
import re
import select
import signal
import struct
import sys
import termios
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt_screen import Screen  # noqa: E402

MPIDBG, PROG, OUTLIER = sys.argv[1], sys.argv[2], sys.argv[3]
COLS, ROWS = 200, 55

pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    launch = os.environ.get(
        "LAUNCH16", "mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 16"
    ).split()
    os.execv(MPIDBG, [MPIDBG, "run", "--"] + launch + [PROG, "--outlier-rank", OUTLIER])

fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
os.kill(pid, signal.SIGWINCH)
scr = Screen(COLS, ROWS)
exit_status = None


def pump(timeout=0.05):
    global exit_status
    end = time.monotonic() + timeout
    while True:
        r, _, _ = select.select([fd], [], [], max(0.0, end - time.monotonic()))
        if r:
            try:
                data = os.read(fd, 1 << 16)
            except OSError:
                data = b""
            if not data:
                if exit_status is None:
                    _, exit_status = os.waitpid(pid, 0)
                return False
            scr.feed(data)
        if time.monotonic() >= end:
            return True


def wait_for(pred, desc, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            print("  ok: " + desc)
            return
        if not pump(0.05):
            break
    print("FAIL: timed out waiting for %s\n----- screen -----\n%s\n------------------" % (desc, scr.text()))
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    sys.exit(1)


def has(s):
    return lambda: s in scr.text()


def send(data, settle=0.0):
    os.write(fd, data)
    if settle:
        pump(settle)


def command(cmd):
    send(b":")
    pump(0.1)
    send(cmd.encode() + b"\r")


print("== WI-010 sparkline/outlier TUI E2E (16 ranks, outlier rank %s) ==" % OUTLIER)
wait_for(has("16 ranks / "), "session launched", 120)
command("break rank_outlier.c:37")
wait_for(has("Breakpoint #1"), "breakpoint planted")
send(b"\x1b[15~")  # F5
wait_for(has("Focus: $all [16 stopped, 0 running]"), "all 16 ranks stopped after loop", 90)
badge = "NaN! [%s]" % OUTLIER
wait_for(has(badge), "Locals shows `%s` badge for residual" % badge, 30)

# Select `residual` in the Locals pane, then press `o` exactly once.
send(b"\t", 0.2)
send(b"\t", 0.3)  # StackTree -> Source -> Locals
for _ in range(20):
    if any(re.search(r"\bresidual\b", row) for row in scr.highlighted_rows()):
        break
    send(b"j", 0.15)
else:
    print("FAIL: could not select `residual`\n" + scr.text())
    sys.exit(1)
print("  ok: `residual` selected in Locals")
send(b"o")
wait_for(has("Focus: $outliers [1 stopped, 0 running]"), "one keystroke focused $outliers (1 rank)", 30)
wait_for(has("Defined $outliers = [%s]" % OUTLIER), "console reports $outliers = [%s]" % OUTLIER, 10)
wait_for(has("[*$outliers(1)]"), "$outliers process-group tab is active", 10)

send(b"q")
end = time.monotonic() + 30
while exit_status is None and time.monotonic() < end:
    pump(0.1)
if exit_status is None or not os.WIFEXITED(exit_status) or os.WEXITSTATUS(exit_status) != 0:
    print("FAIL: mpidbg did not exit cleanly (%r)" % (exit_status,))
    sys.exit(1)
print("=== WI-010 TUI SPARKLINE/OUTLIER E2E PASSED ===")
