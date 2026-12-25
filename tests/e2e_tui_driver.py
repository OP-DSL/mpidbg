#!/usr/bin/env python3
"""Pty-driven live E2E for the WI-009 split-pane TUI (stdlib only; runs on `cl`).

Spawns `mpidbg run -- mpirun -np 16 <prog>` on a real pseudo-terminal, parses the emitted
VT byte stream into a screen model, and drives it with keystrokes and SGR mouse clicks:
  1. `:break`, F5  -> source gutter shows `●►16` on the stop line
  2. step rank 7 into `advance_iter` -> Parallel Stack Tree diverges (★)
  3. select tree branch + Enter -> focus/Source/Locals update for ranks [7]
  4. gutter mouse click plants a breakpoint
  5. resize (SIGWINCH) -> full repaint, every clear inside a synchronized-update bracket
  6. key-burst frame pacing: <= 60 FPS cap, low per-key latency, no dropped keys
  7. `q` -> clean exit, terminal restored

Usage: e2e_tui_driver.py <mpidbg-binary> <program>
       (launcher from $LAUNCH16, default Open MPI `mpirun ... -np 16`)
       MPIDBG_TUI_CMD='ssh -tt cl ...' e2e_tui_driver.py - -
         (drive a remote TUI through a real SSH session, e.g. from a laptop)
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

MPIDBG, PROG = sys.argv[1], sys.argv[2]
COLS, ROWS = 160, 45

from vt_screen import Screen  # noqa: E402  (shared VT model, tests/vt_screen.py)


def set_winsize(fd, cols, rows):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    if os.environ.get("MPIDBG_TUI_CMD"):
        os.execv("/bin/sh", ["/bin/sh", "-c", os.environ["MPIDBG_TUI_CMD"]])
    launch = os.environ.get(
        "LAUNCH16", "mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 16"
    ).split()
    os.execv(MPIDBG, [MPIDBG, "run", "--"] + launch + [PROG])

set_winsize(fd, COLS, ROWS)
os.kill(pid, signal.SIGWINCH)
scr = Screen(COLS, ROWS)
exit_status = None


def pump(timeout=0.05):
    global exit_status
    end = time.monotonic() + timeout
    while True:
        rem = end - time.monotonic()
        r, _, _ = select.select([fd], [], [], max(0.0, rem))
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
            print(f"  ok: {desc}")
            return
        if not pump(0.05):
            break
    print(f"FAIL: timed out waiting for {desc}\n----- screen -----\n{scr.text()}\n------------------")
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    sys.exit(1)


def has(s):
    return lambda: s in scr.text()


def send(data: bytes, settle=0.0):
    os.write(fd, data)
    if settle:
        pump(settle)


def command(cmd):
    send(b":")
    pump(0.1)
    send(cmd.encode() + b"\r")


def click(x, y):
    # SGR (1006) mouse: 1-based coords, press `M` then release `m`.
    send(f"\x1b[<0;{x + 1};{y + 1}M\x1b[<0;{x + 1};{y + 1}m".encode())


F5, F11 = b"\x1b[15~", b"\x1b[23~"

print("== WI-009 live TUI E2E (16-rank mpirun) ==")
wait_for(has("16 ranks / "), "session launched & rendered", 120)
wait_for(has("Parallel Stack Tree"), "split-pane layout")

# (the TUI stops after MPI_Init by default: no hidden start-at-main probes, so this is breakpoint #1)
# 1. Breakpoint + continue: gutter shows breakpoint dot and 16 stopped ranks on line 13.
command("break cli_iter_test.c:13")
wait_for(has("Breakpoint #1"), "breakpoint planted via :break")
send(F5)
wait_for(has("●►16"), "gutter `●►16` on stop line after F5", 90)
wait_for(has("Focus: $all [16 stopped, 0 running]"), "title bar stop counts")
wait_for(lambda: "[0-6, 8-15]: 10" in scr.text() and "[7]: 9" in scr.text(), "locals collapse iter (10 vs 9)")

# 2. Step only rank 7 into advance_iter -> tree diverges.
command("focus [7]")
wait_for(has("Focus: [7]"), "focus [7]")
send(F11)
wait_for(has("advance_iter [7] (1)"), "stack tree divergence advance_iter [7]", 60)
command("focus $all")
wait_for(has("Focus: $all"), "refocus $all")

# 3. Select the divergent branch in the tree with the keyboard and press Enter.
pos = scr.find("advance_iter [7] (1)")
main_pos = scr.find("main [0-15] (16)")
assert pos and main_pos, scr.text()
for _ in range(8):
    send(b"k", 0.02)  # selection to top row (`main`)
for _ in range(pos[1] - main_pos[1]):
    send(b"j", 0.05)
send(b"\r")
wait_for(has("Focus: [7]"), "tree Enter focuses branch pset")
wait_for(lambda: re.search(r"Source: \S*cli_iter_test\.c:[45]\b", scr.text()), "source jumped to advance_iter")
wait_for(lambda: "Locals [7]" in scr.text() and re.search(r"iter = 9\b", scr.text()), "locals show rank 7 only")

# 4. Mouse: click the gutter two lines below the stop line (line 15) to plant a breakpoint.
command("focus $all")
wait_for(has("Focus: $all"), "refocus $all for mouse test")
wait_for(has("●►15"), "source back on line 13 (15 ranks stopped there, rank 7 stepped away)")
stop = scr.find("●►15")
click(stop[0], stop[1] + 2)
wait_for(has("Breakpoint #2"), "gutter mouse click planted breakpoint #2")
wait_for(lambda: scr.find("●►15") and scr.grid[scr.find("●►15")[1] + 2][stop[0]] == "●",
         "new breakpoint dot rendered in gutter")

# 5. Resize: shrink then grow; frames must repaint fully with clears only inside sync brackets.
frames_before = scr.frames
for cols, rows in ((120, 36), (200, 55)):
    set_winsize(fd, cols, rows)
    scr.resize(cols, rows)
    os.kill(pid, signal.SIGWINCH)
    wait_for(lambda: scr.frames > frames_before and "Parallel Stack Tree" in scr.text()
             and "[c] Cont" in scr.text(), f"repaint after resize to {cols}x{rows}", 10)
    frames_before = scr.frames
assert scr.clears_outside_sync == 0, f"{scr.clears_outside_sync} screen clears outside synchronized updates"
print(f"  ok: {scr.clears} full clears, all inside synchronized-update brackets (no flicker)")

# 6. Frame pacing: 120 keystrokes at ~250 Hz into the command prompt must all be applied
#    (no dropped input) while the render loop stays capped at ~60 FPS.
send(b":")
pump(0.3)
f0 = scr.frames
for _ in range(120):
    send(b"x")
    pump(0.004)
pump(0.5)
wait_for(lambda: re.search(r"x{120}█", scr.text()), "all 120 burst keystrokes rendered in prompt", 5)
times = scr.frame_times[f0:]
window = times[-1] - times[0]
fps = (len(times) - 1) / window if window > 0 else 0.0
gaps = [b - a for a, b in zip(times, times[1:])]
print(f"  burst: {len(times)} frames over {window:.2f}s -> {fps:.1f} FPS, "
      f"min inter-frame gap {1000 * min(gaps):.1f} ms")
assert fps <= 66, f"frame cap exceeded: {fps:.1f} FPS"
assert fps >= 40, f"render loop too slow under input load: {fps:.1f} FPS"

# Single-key latency: time from keypress to the next completed frame.
lat = []
for _ in range(20):
    f = scr.frames
    t = time.monotonic()
    send(b"y")
    while scr.frames == f and time.monotonic() - t < 1.0:
        pump(0.001)
    lat.append(1000 * (time.monotonic() - t))
    pump(0.03)
lat.sort()
print(f"  key->frame latency: median {lat[len(lat) // 2]:.1f} ms, max {lat[-1]:.1f} ms")
max_median = float(os.environ.get("MPIDBG_TUI_MAX_LATENCY_MS", "40"))
assert lat[len(lat) // 2] < max_median, "key->frame latency too high"
send(b"\x1b")  # Esc: leave command prompt
pump(0.3)

# 7. Quit cleanly: job killed, terminal restored (left alternate screen, cursor shown), nothing printed after.
send(b"q")
end = time.monotonic() + 30
while exit_status is None and time.monotonic() < end:
    pump(0.1)
if exit_status is None:
    os.kill(pid, signal.SIGKILL)
    print("FAIL: mpidbg did not exit after `q`")
    sys.exit(1)
tail = bytes(scr.raw[-4096:])
assert os.WIFEXITED(exit_status) and os.WEXITSTATUS(exit_status) == 0, f"exit status {exit_status}"
assert b"\x1b[?1049l" in tail and b"\x1b[?25h" in tail, "terminal not restored"
assert b"Session terminated." not in tail, tail[-400:]
after = tail.split(b"\x1b[?1049l")[-1].replace(b"\x1b[?25h", b"").strip()
assert not after, "text printed after leaving the TUI: %r" % after[-300:]
assert b"stopped in _start" not in bytes(scr.raw[: scr.raw.find(b"\x1b[?1049h")]), "rank listing printed before the TUI opened"
print("  ok: `q` killed job, restored terminal, exit 0, no output before/after the UI")
print("=== WI-009 E2E TUI SESSION PASSED ===")
