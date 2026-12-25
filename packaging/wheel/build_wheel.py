#!/usr/bin/env python3
"""Pack an installed mpidbg prefix into a Python wheel (`pip install mpidbg`, `uvx mpidbg`).

    cargo build --release --locked --bins
    ./scripts/install.sh PREFIX release
    python3 packaging/wheel/build_wheel.py PREFIX --plat-tag manylinux_2_28_x86_64 [--tag v0.1.0-rc1] [-o dist]

The wheel has no Python module. It uses the two wheel install schemes that keep the layout of the prefix, which is
where the binaries look for each other (`locate_daemon_binary`, `locate_shim_lib`):

    mpidbg-X.data/scripts/*          -> <env>/bin/{mpidbg,mpidbg-daemon}
    mpidbg-X.data/data/lib/mpidbg/*  -> <env>/lib/mpidbg/

It does not check that the binaries match the platform tag: build them in the manylinux container of that tag (see
.github/workflows/release.yml, which also checks the glibc symbol versions). Python 3.8+ standard library only.
"""

import argparse
import base64
import hashlib
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BINARIES = ["mpidbg", "mpidbg-daemon"]
LIBRARIES = ["libmpidbg_crash_guard.so", "libmpidbg_heap_tracker.so", "libmpidbg_heap_tracker_static.a"]


def cargo_version():
    text = (REPO / "Cargo.toml").read_text()
    m = re.search(r'^\[workspace\.package\]\n(?:(?!\[).*\n)*?version = "([^"]+)"', text, re.M)
    if not m:
        sys.exit("error: no version in [workspace.package] of Cargo.toml")
    return m.group(1)


def wheel_version(tag):
    """PEP 440 version for a release tag; the tag must carry the version of Cargo.toml."""
    base = cargo_version()
    if tag is None:
        return base
    m = re.fullmatch(r"v?(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.?(\d+))?", tag)
    if not m:
        # a workflow_dispatch label such as "dev"
        return base + ".dev0"
    if m.group(1) != base:
        sys.exit(f"error: tag {tag} does not match version {base} in Cargo.toml")
    pre = {"alpha": "a", "beta": "b", "rc": "rc"}.get(m.group(2), "")
    return base + (pre + m.group(3) if pre else "")


def metadata(version, experimental, has_notices):
    summary = "Parallel debugger for MPI programs on HPC clusters (prebuilt binaries)"
    if experimental:
        summary += " - experimental on this architecture"
    head = [
        "Metadata-Version: 2.4",
        "Name: mpidbg",
        f"Version: {version}",
        f"Summary: {summary}",
        "License-Expression: Apache-2.0",
        "License-File: LICENSE",
    ]
    if has_notices:
        head.append("License-File: THIRD_PARTY_NOTICES")
    head.extend([
        "Keywords: mpi,hpc,debugger,gdb,slurm",
        "Project-URL: Source, https://github.com/OP-DSL/mpidbg",
        "Classifier: Environment :: Console",
        "Classifier: Intended Audience :: Developers",
        "Classifier: Intended Audience :: Science/Research",
        "Classifier: Operating System :: POSIX :: Linux",
        "Classifier: Programming Language :: Rust",
        "Classifier: Topic :: Software Development :: Debuggers",
        "Requires-Python: >=3.8",
        "Description-Content-Type: text/markdown",
    ])
    return "\n".join(head) + "\n\n" + (Path(__file__).parent / "README.md").read_text()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("prefix", type=Path, help="prefix written by scripts/install.sh")
    p.add_argument("--plat-tag", required=True, help="wheel platform tag, e.g. manylinux_2_28_x86_64")
    p.add_argument("--tag", help="release tag, e.g. v0.1.0-rc1 (default: the version in Cargo.toml)")
    p.add_argument("--notices", type=Path, default=None, help="path to THIRD_PARTY_NOTICES file")
    p.add_argument("--experimental", action="store_true", help="say so in the package summary")
    p.add_argument("-o", "--outdir", type=Path, default=Path("dist"))
    args = p.parse_args()

    notices_path = args.notices
    if notices_path is None:
        candidate = args.prefix / "THIRD_PARTY_NOTICES"
        if candidate.is_file():
            notices_path = candidate
    if notices_path is None or not notices_path.is_file():
        sys.exit(
            "error: THIRD_PARTY_NOTICES is required for wheel packaging "
            "(generate it with packaging/generate_third_party_notices.py and pass --notices)"
        )

    version = wheel_version(args.tag)
    dist_info, data = f"mpidbg-{version}.dist-info", f"mpidbg-{version}.data"
    members = []  # (name in the wheel, content, mode)
    for name in BINARIES:
        members.append((f"{data}/scripts/{name}", (args.prefix / "bin" / name).read_bytes(), 0o755))
    for name in LIBRARIES:
        members.append((f"{data}/data/lib/mpidbg/{name}", (args.prefix / "lib/mpidbg" / name).read_bytes(), 0o644))
    wheel = (
        "Wheel-Version: 1.0\n"
        "Generator: mpidbg build_wheel.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{args.plat_tag}\n"
    )
    members.append((f"{dist_info}/licenses/LICENSE", (REPO / "LICENSE").read_bytes(), 0o644))
    members.append((f"{dist_info}/licenses/THIRD_PARTY_NOTICES", notices_path.read_bytes(), 0o644))
    members.append((f"{dist_info}/WHEEL", wheel.encode(), 0o644))
    members.append((f"{dist_info}/METADATA", metadata(version, args.experimental, True).encode(), 0o644))

    record = ""
    for name, content, _ in members:
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        record += f"{name},sha256={digest},{len(content)}\n"
    record += f"{dist_info}/RECORD,,\n"
    members.append((f"{dist_info}/RECORD", record.encode(), 0o644))

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"mpidbg-{version}-py3-none-{args.plat_tag}.whl"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, content, mode in members:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))  # fixed time: same input, same wheel
            info.external_attr = (0o100000 | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, content)
    print(out)


if __name__ == "__main__":
    main()
