#!/usr/bin/env python3
"""Record a scripted mpidbg session on a real pseudo-terminal as an asciicast v2 file.

Runs on a cluster node (stdlib only; inside a Slurm allocation, see make.sh). It builds the demo
program(s), starts the debugger on a pty, then plays the `.demo` script: types commands at human
speed, waits for the debugger's actual output, presses TUI keys, and writes every byte the debugger
prints with its timestamp. Nothing is faked: the cast is what the debugger really printed.

    record.py [--out DIR] demo.demo [demo2.demo ...]

.demo format: `key: value` header lines, a line `---`, then steps (one per line, `#` comments).
Header:  title, size (COLSxROWS), mode (cli|tui), build (repeatable: a scenario name or a .c path),
         shell (cli only: the command line shown as `$ ...` before the debugger starts),
         cmd (what to run; `{bin}` is the directory holding mpidbg and the built programs)
Steps:   type: TEXT        enter TEXT (all at once), then press Enter
         keys: TEXT        press each character (no Enter)
         key: NAME         tab, shift-tab, enter, esc, up, down, ctrl-c, f5, f10, ...
         wait: TEXT        wait until TEXT is on screen / in the new output (default 120 s)
         wait-re: REGEX    same, with a regular expression
         select-row: TEXT  (tui) press j until the highlighted row contains TEXT
         pause: SECONDS    keep the screen still (readers need time)
         freeze:           stop recording here (the remaining steps only quit the debugger)
"""

import codecs
import fcntl
import json
import os
import pty
import random
import re
import select
import shlex
import signal
import struct
import subprocess
import sys
import termios
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tests"))
from vt_screen import Screen  # noqa: E402

ANSI_RE = re.compile(r"\x1b\[[0-9;?<>=]*[@-~]|\x1b[()][0-9A-B]|\x1b[=>]")
KEYS = {
    "enter": b"\r", "tab": b"\t", "shift-tab": b"\x1b[Z", "esc": b"\x1b", "space": b" ",
    "up": b"\x1b[A", "down": b"\x1b[B", "right": b"\x1b[C", "left": b"\x1b[D",
    "ctrl-c": b"\x03", "f5": b"\x1b[15~", "f6": b"\x1b[17~", "f8": b"\x1b[19~",
    "f10": b"\x1b[21~", "f11": b"\x1b[23~",
}


def parse_demo(path):
    head, steps, in_steps = {"build": []}, [], False
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if not in_steps:
            if line.strip() == "---":
                in_steps = True
            elif line.strip() and not line.lstrip().startswith("#"):
                k, _, v = line.partition(":")
                k, v = k.strip(), v.strip()
                if k == "build":
                    head["build"].append(v)
                else:
                    head[k] = v
        elif line.strip() and not line.lstrip().startswith("#"):
            k, _, v = line.partition(":")
            steps.append((k.strip(), v.lstrip()))
    return head, steps


def build(items, bindir):
    mpicc = os.environ.get("MPICC", "mpicc")
    for item in items:
        if item.endswith(".c"):
            out = os.path.join(bindir, os.path.basename(item)[:-2])
            subprocess.check_call([mpicc, "-g", "-O0", "-fno-omit-frame-pointer", "-o", out,
                                   os.path.join(REPO, item), "-lm"])
        else:  # a scenario name: reuse the scenario runner's (CPU, CUDA or HIP) build step
            subprocess.check_call([os.path.join(REPO, "tests/run_scenarios.sh"), "--build-only", item],
                                  cwd=REPO, stdout=subprocess.DEVNULL)
            src = os.path.join(REPO, "target/scenario-bin", item)
            dst = os.path.join(bindir, item)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)


class Recorder:
    def __init__(self, cols, rows, mode):
        self.cols, self.rows, self.mode = cols, rows, mode
        self.events = []
        self.t0 = time.monotonic()
        self.screen = Screen(cols, rows)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.since = ""  # plain text printed since the last step
        self.fd = None
        self.pid = None
        self.exit_status = None
        self.rng = random.Random(7)
        self.frozen = False  # after `freeze:` nothing more is recorded

    def emit(self, text):
        if self.frozen:
            return
        self.events.append([round(time.monotonic() - self.t0, 4), "o", text])

    def pump(self, timeout=0.05):
        """Read what the child printed; returns False once it has exited."""
        if self.fd is None:
            return True
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return True
        try:
            data = os.read(self.fd, 65536)
        except OSError:
            data = b""
        if not data:
            self.exit_status = self._reap()
            self.fd = None
            return False
        text = self.dec.decode(data)
        if text:
            self.emit(text)
            self.since += ANSI_RE.sub("", text)
        self.screen.feed(data)
        return True

    def _reap(self):
        try:
            _, st = os.waitpid(self.pid, 0)
            return st
        except ChildProcessError:
            return 0

    def settle(self, secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            if not self.pump(0.02):
                break

    def send(self, data):
        if self.fd is not None:
            os.write(self.fd, data)

    def type_text(self, text, enter):
        """Enter the whole text at once (a demo needs the result, not the typing), then Enter."""
        self.send(text.encode())
        self.settle(0.45)
        if enter:
            self.send(b"\r")

    def seen(self, literal=None, regex=None):
        hay = self.screen.text() if self.mode == "tui" else self.since
        if literal is not None:
            return literal in hay
        return re.search(regex, hay, re.M) is not None

    def wait(self, literal=None, regex=None, timeout=120):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.seen(literal, regex):
                return
            if not self.pump(0.05):
                break
        raise SystemExit("timed out waiting for %r\n--- screen ---\n%s\n--- recent ---\n%s"
                         % (literal or regex, self.screen.text(), self.since[-1500:]))


def record(demo_path, outdir):
    head, steps = parse_demo(demo_path)
    name = os.path.splitext(os.path.basename(demo_path))[0]
    cols, rows = [int(x) for x in head.get("size", "100x28").split("x")]
    mode = head.get("mode", "cli")
    bindir = os.path.join(REPO, "target", "demo-bin")
    os.makedirs(bindir, exist_ok=True)
    link = os.path.join(bindir, "mpidbg")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.join(REPO, "target", "debug", "mpidbg"), link)
    build(head["build"], bindir)

    rec = Recorder(cols, rows, mode)
    env = dict(os.environ, TERM="xterm-256color", COLUMNS=str(cols), LINES=str(rows),
               PATH=bindir + os.pathsep + os.environ["PATH"], PS1="$ ",
               OMPI_MCA_ras="^slurm", OMPI_MCA_plm="isolated", PRTE_MCA_rmaps_default_mapping_policy=":oversubscribe")
    env.pop("SLURM_PROCID", None)
    if head.get("shell"):
        rec.emit("\x1b[1;32m$\x1b[0m %s\r\n" % head["shell"])
    argv = shlex.split(head["cmd"].replace("{bin}", bindir))
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(bindir)
        os.execvpe(argv[0], argv, env)
    rec.pid, rec.fd = pid, fd
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    os.kill(pid, signal.SIGWINCH)

    try:
        for kind, arg in steps:
            if kind == "type":
                rec.since = ""
                rec.type_text(arg, enter=True)
            elif kind == "keys":
                rec.since = ""
                rec.type_text(arg, enter=False)
            elif kind == "key":
                rec.since = ""
                rec.send(KEYS[arg.strip().lower()])
                rec.settle(0.15)
            elif kind == "wait":
                rec.wait(literal=arg)
            elif kind == "wait-re":
                rec.wait(regex=arg)
            elif kind == "freeze":
                rec.frozen = True  # the screen so far is the last frame; the rest only shuts the debugger down
            elif kind == "pause":
                rec.settle(float(arg))
            elif kind == "select-row":
                for _ in range(40):
                    if any(arg in row for row in rec.screen.highlighted_rows()):
                        break
                    rec.send(b"j")
                    rec.settle(0.12)
                else:
                    raise SystemExit("could not select row %r\n%s" % (arg, rec.screen.text()))
            else:
                raise SystemExit("unknown step %r" % kind)
        end = time.monotonic() + 30
        while rec.fd is not None and time.monotonic() < end:
            rec.pump(0.1)
    except SystemExit:
        os.kill(pid, signal.SIGKILL)
        raise
    finally:
        if rec.fd is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name + ".cast")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"version": 2, "width": cols, "height": rows, "timestamp": 0,
                            "title": head.get("title", name),
                            "env": {"TERM": "xterm-256color", "SHELL": "/bin/bash"}}) + "\n")
        for ev in rec.events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    print("recorded %s: %d events, %.1fs" % (path, len(rec.events), rec.events[-1][0]))


def main():
    args = sys.argv[1:]
    out = os.path.join(REPO, "target", "demos")
    if args[:1] == ["--out"]:
        out, args = args[1], args[2:]
    if os.environ.get("SLURM_PROCID", "0") != "0":
        return  # started by `srun -n N`: record once
    for a in args:
        record(a, out)


if __name__ == "__main__":
    main()
