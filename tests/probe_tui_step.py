#!/usr/bin/env python3
"""Probe: time F10 (next) -> Source line change in the real TUI. Usage: probe_tui_step.py <mpidbg> <prog> [np]"""
import fcntl, os, pty, re, select, signal, struct, sys, termios, time
sys.path.insert(0, os.path.dirname(__file__))
from vt_screen import Screen
MPIDBG, PROG = sys.argv[1], sys.argv[2]
NP = sys.argv[3] if len(sys.argv) > 3 else "4"
EXTRA = sys.argv[4:] 
pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    os.execv(MPIDBG, [MPIDBG, "run"] + EXTRA + ["--", "mpirun", "--mca", "ras", "^slurm", "--mca", "plm", "isolated", "--oversubscribe", "-np", NP, PROG])
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 45, 160, 0, 0)); os.kill(pid, signal.SIGWINCH)
scr = Screen(160, 45)
def pump(t):
    end = time.monotonic() + t
    while time.monotonic() < end:
        r, _, _ = select.select([fd], [], [], max(0, end - time.monotonic()))
        if r:
            try: d = os.read(fd, 65536)
            except OSError: return
            if not d: return
            scr.feed(d)
def src_title():
    m = re.search(r"Source: (\S+:\d+)", scr.text()); return m.group(1) if m else None
def busy():
    return bool(re.search(r"[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]", scr.text()))
FAILED = False
t0 = time.monotonic()
while src_title() is None or ":1" == "":
    pump(0.05)
    if time.monotonic() - t0 > 90: print(scr.text()); sys.exit(1)
pump(1.0)
print(f"initial {src_title()} after {time.monotonic()-t0:.1f}s")
for i in range(int(os.environ.get('STEPS','9'))):
    before = src_title(); t = time.monotonic()
    os.write(fd, os.environ.get("KEY", "\x1b[21~").encode().decode("unicode_escape").encode("latin1"))  # default F10
    while time.monotonic() - t < 12:
        pump(0.02)
        if src_title() != before and not busy(): break
    if os.environ.get('DUMP') and i+1==int(os.environ['DUMP']): print(scr.text())
    dt = time.monotonic() - t
    print(f"next #{i+1}: {before} -> {src_title()} in {dt:.2f}s")
    if os.environ.get("ASSERT") and 2 < i + 1 <= int(os.environ["ASSERT"]) and (dt > 5 or src_title() == before):
        print("FAIL: step did not advance promptly"); FAILED = True
    pump(0.3)
os.write(fd, b"q"); pump(2)
try: os.kill(pid, signal.SIGKILL)
except ProcessLookupError: pass
sys.exit(1 if FAILED else 0)
