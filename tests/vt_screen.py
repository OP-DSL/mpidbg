"""Minimal VT screen model shared by the pty-driven TUI E2E drivers (stdlib only, Python 3.6+).

Handles what crossterm/ratatui emit: CUP, ED, EL, SGR (tracking selected-row highlight),
alternate-screen switches and DEC 2026 synchronized-update brackets (frame counting).
"""

import re
import time

CSI_RE = re.compile(rb"\x1b\[([0-9;?<>=]*)([@-~])")


class Screen:
    """Minimal VT screen model: enough for crossterm/ratatui output (CUP, ED, EL, SGR, modes)."""

    def __init__(self, cols, rows):
        self.resize(cols, rows)
        self.raw = bytearray()
        self.pending = b""
        self.sync_depth = 0
        self.frames = 0  # completed synchronized updates (?2026l)
        self.frame_times = []
        self.clears = 0
        self.clears_outside_sync = 0

    def resize(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.grid = [[" "] * cols for _ in range(rows)]
        self.hl = [[False] * cols for _ in range(rows)]
        self.cx = self.cy = 0
        self.cur_hl = False

    def feed(self, data: bytes):
        self.raw += data
        buf = self.pending + data
        self.pending = b""
        i = 0
        text_start = 0
        n = len(buf)
        while i < n:
            if buf[i] == 0x1B:
                self._text(buf[text_start:i])
                if i + 1 >= n:
                    self.pending = buf[i:]
                    return
                if buf[i + 1 : i + 2] == b"[":
                    m = CSI_RE.match(buf, i)
                    if not m:
                        # incomplete sequence: wait for more bytes
                        self.pending = buf[i:]
                        return
                    self._csi(m.group(1).decode(), m.group(2).decode())
                    i = m.end()
                elif buf[i + 1 : i + 2] in (b"(", b")"):
                    i += 3
                else:
                    i += 2
                text_start = i
            else:
                i += 1
        # keep an incomplete trailing UTF-8 sequence for the next chunk
        tail = buf[text_start:]
        cut = len(tail)
        for k in range(1, min(4, len(tail)) + 1):
            b = tail[-k]
            if b & 0xC0 == 0xC0:  # lead byte
                need = 2 if b & 0xE0 == 0xC0 else 3 if b & 0xF0 == 0xE0 else 4
                if k < need:
                    cut = len(tail) - k
                break
            if b & 0x80 == 0:
                break
        self._text(tail[:cut])
        self.pending = tail[cut:]

    def _text(self, chunk: bytes):
        if not chunk:
            return
        for ch in chunk.decode("utf-8", errors="replace"):
            if ch == "\r":
                self.cx = 0
            elif ch == "\n":
                self.cy = min(self.cy + 1, self.rows - 1)
            elif ch >= " ":
                if 0 <= self.cy < self.rows and 0 <= self.cx < self.cols:
                    self.grid[self.cy][self.cx] = ch
                    self.hl[self.cy][self.cx] = self.cur_hl
                self.cx += 1

    def _csi(self, params: str, final: str):
        if params in ("?1049", "?47", "?1047") and final in "hl":
            # Alternate screen switch: a real terminal shows a fresh (blank) buffer.
            self.grid = [[" "] * self.cols for _ in range(self.rows)]
            self.hl = [[False] * self.cols for _ in range(self.rows)]
            return
        if params.startswith("?"):
            if params == "?2026h" or (params == "?2026" and final == "h"):
                self.sync_depth += 1
            elif params == "?2026" and final == "l":
                self.sync_depth = max(0, self.sync_depth - 1)
                self.frames += 1
                self.frame_times.append(time.monotonic())
            return
        nums = [int(p) if p else 0 for p in params.split(";")] if params else []
        if final == "m":
            # Track "selected row" styling: reverse video or a cyan background (ratatui/crossterm).
            p = params.split(";") if params else ["0"]
            k = 0
            while k < len(p):
                if p[k] in ("", "0", "27", "49"):
                    self.cur_hl = False
                elif p[k] in ("7", "46"):
                    self.cur_hl = True
                elif p[k] == "48" and k + 2 < len(p) and p[k + 1] == "5":
                    self.cur_hl = p[k + 2] in ("6", "14")
                    k += 2
                k += 1
            return
        if final == "H":
            r = (nums[0] if nums else 1) or 1
            c = (nums[1] if len(nums) > 1 else 1) or 1
            self.cy, self.cx = r - 1, c - 1
        elif final == "J":
            if (nums[0] if nums else 0) in (2, 3):
                self.clears += 1
                if self.sync_depth == 0:
                    self.clears_outside_sync += 1
                self.grid = [[" "] * self.cols for _ in range(self.rows)]
        elif final == "K":
            if 0 <= self.cy < self.rows:
                for x in range(self.cx, self.cols):
                    self.grid[self.cy][x] = " "

    def text(self):
        return "\n".join("".join(r) for r in self.grid)

    def highlighted_rows(self):
        """Text of rows that contain highlighted (selected) cells."""
        return ["".join(r) for r, h in zip(self.grid, self.hl) if any(h)]

    def find(self, needle):
        for y, row in enumerate(self.grid):
            x = "".join(row).find(needle)
            if x >= 0:
                return x, y
        return None
