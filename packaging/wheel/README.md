# mpidbg

An open-source parallel debugger for MPI programs on HPC clusters: terminal UI, scriptable command line, and batch
triage reports, for C, C++, Fortran and Python, with CUDA and ROCm support. It launches your normal command
(`mpirun`, `srun`, ...) and drives the `gdb`, `cuda-gdb` or `rocgdb` already installed on the cluster.

```bash
pip install mpidbg          # or: uv tool install mpidbg
mpidbg run -- mpirun -np 8 ./app
mpidbg --agent run -- mpirun -np 8 ./app     # short text report instead of a UI
```

This package carries the two prebuilt programs (`mpidbg`, `mpidbg-daemon`) and their preload libraries; there is no
Python module to import.

- **Linux only**, glibc 2.28 or newer (`x86_64` supported; `aarch64` wheels are experimental).
- **`gdb` 8.2 or newer is needed at run time** and is not included.
- Install it into an environment that the compute nodes can see (a shared file system): `mpidbg` starts
  `mpidbg-daemon` on every node of the job from the path it was installed to. `uvx mpidbg` runs from the uv cache, so
  the same holds for the cache directory.
- `run --msgq` compiles a small tracker with the `mpicc` of the job's own MPI.

Documentation and source: <https://github.com/OP-DSL/mpidbg>. License: Apache-2.0.
