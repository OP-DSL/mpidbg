#!/usr/bin/env python3
"""WI-015 TUI check: a kernel breakpoint shows the (Rank, Device, SM, Warp, Lane) focus line (stdlib)."""
import fcntl, os, pty, select, signal, struct, sys, termios, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vt_screen import Screen  # noqa: E402

MPIDBG, PROG, LINE = sys.argv[1], sys.argv[2], sys.argv[3]
HIP = os.environ.get("GPU_KIND") == "hip"  # rocgdb: AMDGPU wave/workgroup focus
SRC = "vecadd_hip_mpi.hip" if HIP else "vecadd_cuda_mpi.cu"
pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    launch = os.environ["LAUNCH2"].split()
    os.execv(MPIDBG, [MPIDBG, "run", "--"] + launch + [PROG])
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

wait_for("2 ranks / ", "session launched")
os.write(fd, b":"); pump(0.1); os.write(fd, ("break %s:%s\r" % (SRC, LINE)).encode())
wait_for("Breakpoint #3", "kernel breakpoint planted")
os.write(fd, b"\x1b[15~")  # F5
wait_for("GPU:    [0", "GPU focus line shown", 180)
if HIP:
    wait_for("saxpy_mpi_kernel · AMDGPU dev ", "focus names the kernel and device")
    wait_for("lane 0 · workgroup (0,0,0)", "focus shows wave, lane and workgroup")
    wait_for("active lanes 0xffffffffffffffff (64/64)", "active lane mask shown")
    os.write(fd, b":"); pump(0.1); os.write(fd, b"@[1] gpu lane 5\r")
    wait_for("lane 5 · workgroup (0,0,0)", "focus switch reflected for rank 1")
else:
    wait_for("saxpy_mpi_kernel · CUDA dev ", "focus names the kernel and device")
    wait_for("warp 0 lane 0 · block (0,0,0) thread (0,0,0)", "focus shows (SM, warp, lane) and block/thread")
    wait_for("active lanes 0xffffffff (32/32)", "active lane mask shown")
    os.write(fd, b":"); pump(0.1); os.write(fd, b"@[1] gpu block (1,0,0) thread (5,0,0)\r")
    wait_for("lane 5 · block (1,0,0) thread (5,0,0)", "focus switch reflected for rank 1")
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
print("=== WI-015 TUI GPU focus PASSED ===")
