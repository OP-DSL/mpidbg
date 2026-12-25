# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.cargo import CargoPackage

from spack.package import *


class Mpidbg(CargoPackage):
    """mpidbg is a parallel debugger for MPI programs on HPC clusters. It
    launches or attaches to a whole MPI job, drives one gdb, cuda-gdb or
    rocgdb per rank, and groups, compares and explains the ranks from a
    terminal UI, a command line or a batch report."""

    homepage = "https://github.com/OP-DSL/mpidbg"
    git = "https://github.com/OP-DSL/mpidbg.git"

    maintainers("reguly")

    license("Apache-2.0")

    # No release exists yet. With the first tag, add above this line:
    #   url = "https://github.com/OP-DSL/mpidbg/archive/refs/tags/v0.1.0.tar.gz"
    #   version("0.1.0", sha256="...")     (the output of `spack checksum mpidbg`)
    version("main", branch="main")

    depends_on("c", type="build")
    # rust-version in Cargo.toml
    depends_on("rust@1.90:", type="build")

    # Run as a child process (GDB/MI), never linked.
    depends_on("gdb@8.2:", type="run")

    requires("platform=linux", msg="mpidbg uses ptrace and /proc and runs on Linux only")

    sanity_check_is_file = [
        join_path("bin", "mpidbg"),
        join_path("bin", "mpidbg-daemon"),
        join_path("lib", "mpidbg", "libmpidbg_crash_guard.so"),
        join_path("lib", "mpidbg", "libmpidbg_heap_tracker.so"),
        join_path("lib", "mpidbg", "libmpidbg_heap_tracker_static.a"),
    ]

    # The default `cargo install --path .` does not work on a workspace, and it would leave out the preload
    # libraries that crates/mpidbg-daemon/build.rs compiles next to the binaries.
    def build(self, spec, prefix):
        with working_dir(self.stage.source_path):
            cargo("build", "--release", "--locked", "--bins", "-j", str(make_jobs))

    def install(self, spec, prefix):
        with working_dir(self.stage.source_path):
            Executable("./scripts/install.sh")(prefix, "release")

    @property
    def check_args(self):
        return ["--workspace", "--release", "--locked", "--lib", "--bins"]

    def test_start(self):
        """check that the installed front end and daemon start"""
        # the daemon has no --version
        for name, option in (("mpidbg", "--version"), ("mpidbg-daemon", "--help")):
            with test_part(self, f"test_start_{name}", purpose=f"run {name} {option}"):
                exe = which(join_path(self.prefix.bin, name), required=True)
                out = exe(option, output=str.split, error=str.split)
                assert name in out
