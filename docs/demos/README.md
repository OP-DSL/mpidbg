# Demo animations

The animations in the top-level README are generated from scripts, not recorded by hand.

| File | Role |
|---|---|
| `*.demo` | One script per demo: what program to build, what to run, which keys to press, what to wait for. |
| `record.py` | Runs a `.demo` against the real debugger on a pseudo-terminal (on a cluster node) and writes an [asciicast v2](https://docs.asciinema.org/manual/asciicast/v2/) file with everything the debugger printed. Python stdlib only. |
| `render_svg.py` | Replays a cast through `pyte` and writes an animated SVG (CSS keyframes, no JavaScript). Only screens that stay put for a moment become frames, each shown for a few seconds. |
| `make.sh` | Records CPU and CUDA demos on a cluster, fetches the casts, and renders the SVGs (in `mpidbg-dev`). |

```bash
docs/demos/make.sh                  # record everything on the cluster, render docs/demos/svg/*.svg
docs/demos/make.sh crash            # one demo
RECORD=0 docs/demos/make.sh         # re-render the casts in docs/demos/casts (no cluster needed)
```

Rendered SVGs are committed (`svg/`); raw casts are git-ignored (`casts/`). Rendering needs `pyte`
(`make.sh` installs it into `target/demo-venv`). To keep generated files in a separate repository, set
`MPIDBG_DEMO_ASSETS=/path/to/repo`.

## Writing a demo

```
title: mpidbg: a crash in one of four MPI ranks
size: 150x40                 # terminal columns x rows
mode: tui                    # tui | cli
build: segv_null             # a tests/scenarios name, or a path to a .c file (repeatable)
cmd: {bin}/mpidbg run -- mpirun -np 4 ./segv_null
---
wait: 4 ranks /              # wait until this text is on screen
keys: c                      # press keys (no Enter)
wait: FAULT
keys: :                      # in the TUI, ':' opens the command prompt
type: print g_ptr            # enter text, then Enter
pause: 2
freeze:                      # last frame is this screen
keys: q
```

Steps: `type`, `keys`, `key` (`tab`, `enter`, `esc`, `up`, `f5`, ...), `wait`, `wait-re`, `select-row`
(TUI: move the Locals selection onto a row), `pause`, and `freeze` (stop recording: the screen so far is the
last frame, the remaining steps only quit the debugger). Output is real: if the debugger misbehaves, the demo
fails or shows it.
