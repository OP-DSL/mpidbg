# Installing mpidbg

| Way | Good for | Needs |
|---|---|---|
| [Release tarball](#release-tarball) | any cluster, no compiler, site-wide module | glibc 2.28+ |
| [Python wheel](#python-wheel) | one user, one command | glibc 2.28+, `pip` or `uv` |
| [Spack](#spack) | sites and users that already use Spack | Spack 1.0+, Rust 1.90+, a C compiler |
| [Source](#source) | everything else, and development | Rust 1.90+, a C compiler |

Whichever way you choose:

- **Linux only.** `x86_64` is the supported architecture. `aarch64` builds are **experimental**: see
  [aarch64](#aarch64-experimental).
- **`gdb` 8.2 or newer must be on `PATH`** where the ranks run (`cuda-gdb` or `rocgdb` as well for GPU programs). Set
  `MPIDBG_GDB` to use a particular one.
- **Install on a file system that the compute nodes see**, at the same path. `mpidbg` starts `mpidbg-daemon` on every
  node of the job from the directory it was installed to.
- Keep the layout: `bin/mpidbg`, `bin/mpidbg-daemon` and `lib/mpidbg/`. The installation can be read-only.
- Release tarballs and wheels bundle `THIRD_PARTY_NOTICES` covering every statically linked Rust crate.
- `run --msgq` compiles a small tracker with the `mpicc` of the job's own MPI (or `MPIDBG_MPICC`) and caches it in
  `~/.cache/mpidbg`. mpidbg itself is not tied to an MPI.

Check an installation with `mpidbg --version`, then inside an allocation:

```bash
mpidbg --agent run -- mpirun -np 2 ./app      # or: srun -n 2 ./app
```

## Release tarball

```bash
V=v0.1.0
T=mpidbg-$V-x86_64-unknown-linux-gnu
curl -LO https://github.com/OP-DSL/mpidbg/releases/download/$V/$T.tar.gz
curl -LO https://github.com/OP-DSL/mpidbg/releases/download/$V/$T.tar.gz.sha256
sha256sum -c $T.tar.gz.sha256
mkdir -p /opt/software/mpidbg
tar -xzf $T.tar.gz -C /opt/software/mpidbg
```

The unpacked directory is the prefix: put its `bin` on `PATH`, or load the module that comes with it.

### Environment module

The tarball has a modulefile that finds its own prefix. It is plain Tcl and works with Lmod and Environment Modules:

```bash
module use /opt/software/mpidbg/mpidbg-v0.1.0-x86_64-unknown-linux-gnu/share/modulefiles
module load mpidbg
```

To keep it in your site's module tree, copy it to `<modulepath>/mpidbg/<version>` and set `prefix` in it. The source is
[`packaging/modulefiles/mpidbg`](../packaging/modulefiles/mpidbg).

## Python wheel

Wheels are published on each GitHub release (PyPI publication is planned):

```bash
V=0.1.0
W="https://github.com/OP-DSL/mpidbg/releases/download/v$V/mpidbg-$V-py3-none-manylinux_2_28_x86_64.whl"
pip install "$W"                # into a virtual environment; or: uv tool install "$W"
uvx --from "$W" mpidbg --version  # without installing
```

The wheel carries the same binaries as the tarball. There is no Python module in it, and Python is not needed to run
`mpidbg`. The environment, or the uv cache for `uvx`, must be on a shared file system for jobs with more than one node.

## Spack

The recipe is in this repository as a small Spack repository of its own:

```bash
git clone https://github.com/OP-DSL/mpidbg.git
spack repo add mpidbg/packaging/spack/spack_repo/mpidbg
spack install mpidbg
spack load mpidbg
```

`spack install mpidbg` installs the latest tagged release (`0.1.0`); use `mpidbg@main` to track `main`. Spack otherwise builds Rust and GDB themselves, which takes
long; to use the ones that are there, run `spack external find rust gdb` first, or add them to `packages.yaml`:

```yaml
packages:
  gdb:
    buildable: false
    externals:
    - spec: gdb@8.2
      prefix: /usr
```

To build a source tree you have already checked out, without fetching:

```bash
spack dev-build --source-path $PWD/mpidbg mpidbg@main
```

## Source

Build on the cluster, for example on a login node:

```bash
curl https://sh.rustup.rs -sSf | sh                    # once, in user space, if there is no Rust 1.90 or newer
git clone https://github.com/OP-DSL/mpidbg.git && cd mpidbg
cargo build --release --locked --bins
./scripts/install.sh ~/.local release                  # <prefix>/bin and <prefix>/lib/mpidbg
```

The C compiler builds the preload libraries: `$CC` if set, otherwise `gcc`. On Linux, Cargo also defaults
the Rust linker to `gcc` (via `.cargo/config.toml`) so source builds work cleanly under HPE Cray
`PrgEnv-cray` (where Cray's `cc` wrapper injects clang `-plugin-opt=` flags rejected by `rust-lld` and
can implicitly link Cray MPI libraries into the debugger). On systems without `gcc`, override with
`CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER` / `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER` and
`CC`. Without the install step, `target/release/mpidbg` runs in place.

## VS Code extension (Remote-SSH)

Pre-built `mpidbg-vscode-<tag>.vsix` files (with `.sha256` checksums) are attached to every GitHub
Release, and CI uploads `mpidbg-vscode-vsix` artifacts on pushes to `main` and pull requests.
Install on the Remote-SSH host via **Extensions → … → Install from VSIX…** or:

```bash
code --install-extension mpidbg-vscode-<tag>.vsix
```

See [`editors/vscode/README.md`](../editors/vscode/README.md) for building from source and example
`.vscode/launch.json` configurations.

## aarch64 (experimental)

Releases also have an `aarch64` tarball (`...-aarch64-unknown-linux-gnu-experimental.tar.gz`) and wheel. CI builds and
runs the unit tests, Open MPI scenario suite, and core CPU E2E suite on native `ubuntu-24.04-arm` runners (single node,
Open MPI 4.1, 4 KB pages, no Slurm or GPU); `mpidbg` has not yet been tested on an ARM HPC cluster (e.g. Grace-Hopper /
64 KB pages). Stack sampling uses the native Linux `aarch64` `.eh_frame` CFI unwinder (with AAPCS64 frame-pointer
fallback and `rt_sigreturn` frame recovery); set `MPIDBG_FORCE_GDB_STACKS=1` to force GDB backtraces. Reports are
welcome.
