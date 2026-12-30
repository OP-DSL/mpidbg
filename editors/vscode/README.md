# mpidbg for VS Code (Remote-SSH)

A lightweight Debug Adapter Protocol (`DAP`) extension that connects VS Code over **Remote-SSH** to
`mpidbg dap` with **zero X11 forwarding**. Because `extensionKind` is `["workspace"]`, the extension
runs on the remote cluster login/compute host alongside `mpidbg`, while VS Code renders source,
breakpoints, stacks, variables, and the three MPI webview panels locally.

## Panels (Activity Bar → **mpidbg MPI**)
1. **Parallel Stack Tree** — merged call paths across ranks with rank-count bars, divergence badges,
   one-click rank/pset focus, and click-to-jump-to-source.
2. **Cross-Rank Sparklines** — numeric locals and custom watched expressions with inline SVG
   sparklines (amber outliers, red NaN/Inf markers), min/mean/σ/max stats, and **Focus Outliers**.
3. **MPI Message Queues** — circular SVG wait-for deadlock graph, collective mismatch / incomplete
   collective banners, per-rank pending queue table, and **Focus Deadlocked**.

## Install

### Pre-built `.vsix` (recommended)
Download `mpidbg-vscode-<tag>.vsix` from [GitHub Releases](https://github.com/OP-DSL/mpidbg/releases)
(or the `mpidbg-vscode-vsix` CI artifact from the latest `main` workflow run), then install it on
your Remote-SSH host via **Extensions → … → Install from VSIX…** or:

```bash
code --install-extension mpidbg-vscode-<tag>.vsix
```

### Build from source

```bash
cd editors/vscode
npm ci
npm run compile
npm test
npm run package        # produces mpidbg-vscode-0.1.0.vsix
```

Ensure `mpidbg` and `mpidbg-daemon` are on `PATH` on the remote host, or set `mpidbg.binaryPath`
in Remote Settings.

## Example `.vscode/launch.json`

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "type": "mpidbg",
      "request": "launch",
      "name": "mpidbg: Launch with mpirun",
      "launcher": "mpirun",
      "ranks": 4,
      "program": "${workspaceFolder}/app",
      "cwd": "${workspaceFolder}",
      "msgq": true,
      "stopOnEntry": true
    },
    {
      "type": "mpidbg",
      "request": "launch",
      "name": "mpidbg: Launch in existing Slurm job",
      "launcher": "srun",
      "launcherArgs": ["--jobid=123456", "--overlap"],
      "ranks": 4,
      "program": "${workspaceFolder}/app",
      "cwd": "${workspaceFolder}",
      "msgq": true,
      "stopOnEntry": true
    },
    {
      "type": "mpidbg",
      "request": "launch",
      "name": "mpidbg: Submit new Slurm job (srun)",
      "launcher": "srun",
      "launcherArgs": ["-p", "cpu", "-N", "1", "-t", "00:15:00"],
      "ranks": 4,
      "program": "${workspaceFolder}/app",
      "cwd": "${workspaceFolder}",
      "msgq": true,
      "stopOnEntry": true
    },
    {
      "type": "mpidbg",
      "request": "attach",
      "name": "mpidbg: Attach to Slurm job",
      "slurmJob": 123456
    },
    {
      "type": "mpidbg",
      "request": "attach",
      "name": "mpidbg: Inspect ELF core dumps",
      "core": {
        "program": "${workspaceFolder}/app",
        "cores": ["${workspaceFolder}/cores"]
      }
    }
  ]
}
```

### Slurm notes
- **Existing allocation (`srun`):** `--jobid=123456` (or `"--jobid", "123456"`) starts a new MPI step inside an existing `salloc`/`sbatch` allocation from a login node; omit `--jobid` if VS Code Remote-SSH is already running inside the allocation.
- **Submit a new Slurm job and connect automatically (`srun`):** supported directly! `mpidbg` pauses its startup timeout while Slurm reports the job queued (up to `MPIDBG_QUEUE_TIMEOUT`, default `1800` s / 30 min), connects automatically as soon as the allocation starts, and runs `scancel` if the launch is cancelled.
- **`sbatch` jobs:** automatic `sbatch` submit-and-attach is not built in — use `"request": "attach", "slurmJob": <JOBID>` once the job is running, or run `mpidbg --offline` / `--agent` inside your batch script.

In the Debug Console (`evaluate` with `context: "repl"`), any `mpidbg` command (`ranks`, `focus`,
`why-diverged`, `deadlock`, `array`, ...) works directly alongside normal expression evaluation.
