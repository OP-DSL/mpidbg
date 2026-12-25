#!/usr/bin/env python3
"""WI-011 TUI check: F8 opens the MPI Message Queues & Deadlock Cycle view on a hung job (stdlib)."""
import fcntl, os, pty, select, signal, struct, sys, termios, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt_screen import Screen  # noqa: E402

MPIDBG, PROG = sys.argv[1], sys.argv[2]
pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    launch = os.environ["LAUNCH8"].split()
    os.execv(MPIDBG, [MPIDBG, "run", "--msgq", "--"] + launch + [PROG, "--pair", "--timeout", "90"])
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
os.write(fd, b":"); pump(0.1); os.write(fd, b"set wait-timeout 5\r")
wait_for("wait at most 5s", "short continue timeout")
os.write(fd, b"\x1b[15~")  # F5 continue: ranks 0,1 deadlock, 2-7 wait in a barrier
wait_for("still running after 5s", "job hangs")
os.write(fd, b"\x1b[17~")  # F6 interrupt
wait_for("stopped in", "ranks interrupted")
pump(1.0)
os.write(fd, b"\x1b[19~")  # F8
wait_for("MPI Message Queues & Deadlock Cycle", "F8 overlay opens")
wait_for("wait-for cycle 0 -> 1 -> 0 (MPI_Recv)", "title names the 2-rank cycle")
wait_for("cycle #1 (2 ranks): 0 -> 1 -> 0", "cycle listed")
wait_for("posted recv  <- 1    tag 5", "queue entries listed")
os.write(fd, b"\x1b"); pump(0.5)
wait_for("$deadlocked", "$deadlocked group tab defined")
os.write(fd, b":"); pump(0.1); os.write(fd, b"kill\r"); pump(2.0)
os.write(fd, b"q")
end = time.monotonic() + 30
while time.monotonic() < end:
    try:
        if os.waitpid(pid, os.WNOHANG)[0]:
            break
    except ChildProcessError:
        break
    pump(0.1)
print("=== WI-011 TUI F8 deadlock view PASSED ===")
