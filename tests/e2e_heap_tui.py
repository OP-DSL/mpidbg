#!/usr/bin/env python3
"""WI-018 TUI check: `run --heap` shows the per-rank heap sparkline and a LEAK? badge (stdlib)."""
import fcntl, os, pty, select, signal, struct, sys, termios, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt_screen import Screen  # noqa: E402

MPIDBG, PROG, LINE = sys.argv[1], sys.argv[2], sys.argv[3]
pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    launch = os.environ["LAUNCH8"].split()
    os.execv(MPIDBG, [MPIDBG, "run", "--heap", "--"] + launch + [PROG, "--leak-rank", "3", "--iters", "20"])
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 180, 0, 0))
os.kill(pid, signal.SIGWINCH)
scr = Screen(180, 50)

def pump(t=0.05):
    end = time.monotonic() + t
    while time.monotonic() < end:
        r, _, _ = select.select([fd], [], [], max(0.0, end - time.monotonic()))
        if r:
            try:
                d = os.read(fd, 65536)
            except OSError:
                return
            if not d:
                return
            scr.feed(d)

def wait_for(s, desc, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if s in scr.text():
            print("  ok: " + desc)
            return
        pump(0.1)
    print("FAIL: " + desc + "\n" + scr.text())
    os.kill(pid, signal.SIGKILL)
    sys.exit(1)

wait_for("8 ranks / ", "session launched")
wait_for("Heap:", "heap line shown in the rank bar")
os.write(fd, b":"); pump(0.1); os.write(fd, ("break memory_bugs.c:%s\r" % LINE).encode())
wait_for("Breakpoint #1", "breakpoint planted")
os.write(fd, b"\x1b[15~")
wait_for("LEAK? [3]", "LEAK? badge names rank 3 after the leaking loop")
os.write(fd, b"q")
end = time.monotonic() + 30
while time.monotonic() < end:
    try:
        if os.waitpid(pid, os.WNOHANG)[0]:
            break
    except ChildProcessError:
        break
    pump(0.1)
print("=== WI-018 TUI heap sparkline PASSED ===")
