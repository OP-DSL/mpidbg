#!/usr/bin/env python3
"""Render an asciicast v2 file as a self-contained animated SVG (no JavaScript, GitHub-friendly).

    render_svg.py in.cast out.svg [--min-gap 0.5] [--min-dur 2] [--idle 4] [--hold 4] [--font-size 14]

The cast is replayed through `pyte` (a VT100 emulator); every screen that stays put for a moment becomes a frame
that a CSS keyframe animation shows for its recorded duration. Rows are de-duplicated through
`<use>`, so a typed command or a scrolling log costs only the rows that actually changed.
Long waits are shortened to `--idle` seconds. Needs: pip install pyte (rendering only).
"""

import argparse
import hashlib
import json
import sys
from xml.sax.saxutils import escape

import pyte

BG, FG = "#1b1d26", "#d8dae5"
PALETTE = {
    "black": "#3a3d4d", "red": "#ff6b6b", "green": "#5ad08a", "brown": "#e6c350", "yellow": "#e6c350",
    "blue": "#6ea8fe", "magenta": "#c792ea", "cyan": "#5ccfe6", "white": "#d8dae5",
    "brightblack": "#7a7f99", "brightred": "#ff8c8c", "brightgreen": "#7ee8a8",
    "brightbrown": "#f5d97a", "brightyellow": "#f5d97a", "brightblue": "#8fbcff",
    "brightmagenta": "#dbb0f5", "brightcyan": "#85e0f2", "brightwhite": "#ffffff",
}


def color(name, default):
    if name in (None, "default"):
        return default
    if name in PALETTE:
        return PALETTE[name]
    if len(name) == 6 and all(c in "0123456789abcdefABCDEF" for c in name):
        return "#" + name
    return default


def load_cast(path):
    with open(path, encoding="utf-8") as f:
        header = json.loads(f.readline())
        events = [json.loads(l) for l in f if l.strip()]
    return header, [(float(t), d) for t, k, d in events if k == "o"]


def replay(header, events, min_gap=0.03):
    """Yield (time, screen) snapshots at the end of each burst of output."""
    cols, rows = header["width"], header["height"]
    screen = pyte.Screen(cols, rows)
    stream = pyte.Stream(screen)
    sync = 0
    out = []
    for i, (t, data) in enumerate(events):
        if "\x1b[?1049l" in data:  # TUI left its alternate screen; pyte has none, so stop before the shell output
            break
        sync += data.count("\x1b[?2026h") - data.count("\x1b[?2026l")
        if "\x1b[?1049h" in data:  # entering the alternate screen: it starts blank (pyte has no second buffer)
            pre, _, data = data.partition("\x1b[?1049h")
            stream.feed(pre)
            screen.reset()
        stream.feed(data)
        nxt = events[i + 1][0] if i + 1 < len(events) else None
        if (nxt is None or nxt - t >= min_gap) and sync <= 0:
            out.append((t, snapshot(screen)))
    return out


def snapshot(screen):
    rows = []
    for y in range(screen.lines):
        line = screen.buffer[y]
        cells = [line[x] for x in range(screen.columns)]
        cur = None
        if not screen.cursor.hidden and screen.cursor.y == y:
            cur = screen.cursor.x
        rows.append((tuple(cells), cur))
    return rows


def row_svg(cells, cur, cw, ch, fs):
    """SVG for one row at y=0: background rects, then text runs pinned to the character grid."""
    rects, texts = [], []
    x = 0
    n = len(cells)
    while x < n:
        c = cells[x]
        style = (c.fg, c.bg, c.bold, c.italics, c.underscore, c.reverse)
        end = x + 1
        while end < n and (cells[end].fg, cells[end].bg, cells[end].bold, cells[end].italics,
                           cells[end].underscore, cells[end].reverse) == style:
            end += 1
        fg, bg, bold, ital, under, rev = style
        f, b = color(fg, FG), color(bg, None)
        if rev:
            f, b = (b or BG), (color(fg, FG))
        text = "".join(cells[k].data for k in range(x, end))
        if b:
            rects.append('<rect x="%.2f" y="0" width="%.2f" height="%d" fill="%s"/>' % (x * cw, (end - x) * cw, ch, b))
        if text.strip():
            attrs = 'x="%.2f" y="%d" textLength="%.2f" fill="%s"' % (x * cw, fs, (end - x) * cw, f)
            if bold:
                attrs += ' font-weight="700"'
            if ital:
                attrs += ' font-style="italic"'
            if under:
                attrs += ' text-decoration="underline"'
            texts.append('<text %s>%s</text>' % (attrs, escape(text).replace(" ", " ")))
        x = end
    if cur is not None and cur < n:
        rects.append('<rect x="%.2f" y="1" width="%.2f" height="%d" fill="%s" opacity="0.75"/>' % (cur * cw, cw, ch - 2, FG))
    return "".join(rects) + "".join(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cast")
    ap.add_argument("svg")
    ap.add_argument("--idle", type=float, default=4.0, help="longest time one frame is shown (s)")
    ap.add_argument("--min-dur", type=float, default=2.0, help="shortest time one frame is shown (s)")
    ap.add_argument("--min-gap", type=float, default=0.5,
                    help="only screens that stay unchanged this long become frames (drops typing, spinners, redraws)")
    ap.add_argument("--hold", type=float, default=4.0, help="seconds the last frame stays before looping")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--font-size", type=int, default=14)
    ap.add_argument("--still", type=int, help="write only frame N (negative = from the end) as a static SVG")
    ap.add_argument("--max-frames", type=int, default=600)
    a = ap.parse_args()

    header, events = load_cast(a.cast)
    shots = replay(header, events, a.min_gap)
    cols, rows = header["width"], header["height"]
    title = header.get("title", "mpidbg")

    # Frame durations (idle time capped), identical consecutive frames merged.
    frames = []  # [rows_snapshot, duration]
    for i, (t, snap) in enumerate(shots):
        nxt = shots[i + 1][0] if i + 1 < len(shots) else t + a.hold
        d = (a.hold if i + 1 == len(shots) else max(min(nxt - t, a.idle), a.min_dur)) / a.speed
        if frames and frames[-1][0] == snap:
            frames[-1][1] += d
        else:
            frames.append([snap, d])
    thr = 0.03
    while len(frames) > a.max_frames:  # too many: drop the shortest frames' own time into the previous one
        thr *= 1.5
        merged = []
        for snap, d in frames:
            if merged and d < thr:
                merged[-1][1] += d
            else:
                merged.append([snap, d])
        frames = merged
    if a.still is not None:
        frames = [frames[a.still]]
    total = sum(d for _, d in frames)

    fs = a.font_size
    cw, ch = fs * 0.6, round(fs * 1.3)
    pad, bar = 14, 34
    W, H = round(cols * cw + 2 * pad), rows * ch + bar + 2 * pad

    defs, rowid = [], {}
    def rid(cells, cur):
        key = (cells, cur)
        if key not in rowid:
            body = row_svg(cells, cur, cw, ch, fs)
            rowid[key] = None if not body else "r%d" % len(rowid)
            if body:
                defs.append('<g id="%s">%s</g>' % (rowid[key], body))
        return rowid[key]

    css = [
        "text{font-family:'SFMono-Regular',Menlo,'DejaVu Sans Mono',Consolas,'Liberation Mono',monospace;"
        "font-size:%dpx;white-space:pre}" % fs,
        ".f{opacity:0}",
    ]
    body, t0 = [], 0.0
    for i, (snap, d) in enumerate(frames):
        uses = []
        for y, (cells, cur) in enumerate(snap):
            r = rid(cells, cur)
            if r:
                uses.append('<use href="#%s" y="%d"/>' % (r, y * ch))
        a0, a1 = t0 / total * 100, (t0 + d) / total * 100
        if len(frames) == 1:
            kf = "0%{opacity:1}"
        elif i == 0:
            kf = "0%%{opacity:1}%.4f%%{opacity:0}" % a1
        elif i == len(frames) - 1:
            kf = "0%%{opacity:0}%.4f%%{opacity:1}" % a0
        else:
            kf = "0%%{opacity:0}%.4f%%{opacity:1}%.4f%%{opacity:0}" % (a0, a1)
        css.append("@keyframes k%d{%s}.a%d{animation:k%d %.3fs step-end infinite}" % (i, kf, i, i, total))
        last = ' opacity="1"' if i == len(frames) - 1 else ""
        body.append('<g class="f a%d"%s>%s</g>' % (i, last, "".join(uses)))
        t0 += d

    dots = "".join('<circle cx="%d" cy="%d" r="6" fill="%s"/>' % (pad + 6 + k * 20, bar // 2, c)
                   for k, c in enumerate(("#ff5f57", "#febc2e", "#28c840")))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" aria-label="%s">'
        "<title>%s</title><desc>Animated terminal recording of mpidbg (generated from %s).</desc>"
        "<style>%s</style><defs>%s</defs>"
        '<rect width="%d" height="%d" rx="10" fill="%s"/><rect width="%d" height="%d" rx="10" fill="#272a37"/>'
        '<rect y="20" width="%d" height="%d" fill="#272a37"/>%s'
        '<text x="%d" y="%d" fill="#8b90a8" text-anchor="middle" style="font-size:12px">%s</text>'
        '<g transform="translate(%d,%d)">%s</g></svg>'
    ) % (W, H, W, H, escape(title, {'"': "&quot;"}), escape(title), "the .cast file", "".join(css), "".join(defs),
         W, H, BG, W, bar, W, 14, dots, W // 2, bar // 2 + 4, escape(title), pad, bar + pad, "".join(body))
    with open(a.svg, "w", encoding="utf-8") as f:
        f.write(svg)
    print("%s: %d frames, %.1fs loop, %d unique rows, %.0f KB" % (a.svg, len(frames), total, len(rowid), len(svg) / 1024))


if __name__ == "__main__":
    sys.exit(main())
