# Contributing to `mpidbg`

Thanks for your interest in contributing to `mpidbg`!

## Ground Rules (Architectural Invariants)

Every pull request must preserve four invariants. Where CI checks one it is named; the others are checked by
review and on HPC systems:

1. **Apache-2.0 / GPL isolation:** Never link `libbfd`, `libopcodes`, or GDB internals into `mpidbg` or `mpidbg-daemon`. `gdb`, `cuda-gdb`, and `rocgdb` are driven strictly out-of-process via `--interpreter=mi2 --nx --quiet`. (CI checks the linked libraries, not the process boundary.)
2. **Minimal host-library dependencies:** `mpidbg` and `mpidbg-daemon` must not link host `libncurses`, `libssl`/`libcrypto`, `libzmq`, `libdw`, `libelf`, C `libunwind`, or compile-time `-lpmix` (enforced via `ldd` in `.github/workflows/ci.yml`; the release workflow repeats it for the tarball). Optional runtime libraries (`libompi_dbg_msgq.so`, etc.) may only be opened via `dlopen()` with clean fallback.
3. **GDB/MI2 compatibility:** Keep compatibility down to `GDB 8.2` (Rocky Linux 8 / RHEL 8) through modern GDB, `cuda-gdb`, and `rocgdb`.
4. **Multi-tenant cluster safety:** Preserve mutual HMAC-SHA256 TCP overlay authentication (`MPIDBG_AUTH_TOKEN`), `0700`/`0600` Unix sockets with `SO_PEERCRED`, private directories for anything that is loaded or trusted from disk, and read-only installation prefix support (`SECURITY.md`).

## Development Workflow

```bash
# 1. Build binaries and preload shims
cargo build --locked --workspace --all-targets

# 2. Run formatting, clippy, license check, and unit tests
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
python3 packaging/generate_third_party_notices.py --check
cargo test --locked --workspace --lib --bins

# 3. Run real MPI scenario tests (on Linux with Open MPI or MPICH + gdb)
./tests/run_scenarios.sh -v
```

### Reporting Issues & Submitting Changes
Please open an issue or pull request on GitHub with reproduction steps, MPI/compiler/GDB versions, and OS details.

## Pull Request Checklist
- `cargo fmt --all -- --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings` pass.
- `python3 packaging/generate_third_party_notices.py --check` passes (if `Cargo.toml` / `Cargo.lock` changed, commit both).
- Unit tests (`cargo test --locked --workspace --lib --bins`) and relevant `tests/e2e_*.sh` / `tests/scenarios/` checks pass on Linux with MPI.
- Security-sensitive changes follow [`SECURITY.md`](SECURITY.md).

## Licensing
Contributions are accepted under the [Apache License 2.0](LICENSE).
