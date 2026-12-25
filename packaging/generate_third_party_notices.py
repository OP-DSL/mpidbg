#!/usr/bin/env python3
"""Generate THIRD_PARTY_NOTICES for the Rust crates linked into mpidbg binaries.

Uses only the Python 3.8+ standard library and `cargo metadata --locked`.
Validates every third-party normal dependency of `mpidbg-cli` and `mpidbg-daemon`
against a strict permissive SPDX license allow-list.

Usage:
    python3 packaging/generate_third_party_notices.py --out THIRD_PARTY_NOTICES
    python3 packaging/generate_third_party_notices.py --check
"""

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT_PACKAGES = ("mpidbg-cli", "mpidbg-daemon")

ALLOWED_LICENSES: Set[str] = {
    "MIT",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "Unicode-3.0",
    "Unicode-DFS-2016",
    "CC0-1.0",
    "0BSD",
    "BSL-1.0",
    "Unlicense",
}

NOTICE_FILE_RE = re.compile(
    r"^(LICENSE|LICENCE|COPYING|NOTICE|UNLICENSE)([._-].*)?$", re.IGNORECASE
)


def tokenize_spdx(expr: str) -> List[str]:
    """Tokenize an SPDX license expression into parentheses, operators, and license IDs."""
    # Treat legacy `/` separator as `OR`.
    normalized = re.sub(r"\s*/\s*", " OR ", expr.strip())
    tokens: List[str] = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("(", ")"):
            tokens.append(ch)
            i += 1
            continue
        m = re.match(r"[^\s()]+", normalized[i:])
        assert m is not None
        word = m.group(0)
        tokens.append(word)
        i += len(word)
    # Collapse `A WITH B` into a single token `A WITH B`.
    merged: List[str] = []
    idx = 0
    while idx < len(tokens):
        if (
            idx + 2 < len(tokens)
            and tokens[idx + 1] == "WITH"
            and tokens[idx] not in ("(", ")", "AND", "OR")
        ):
            merged.append(f"{tokens[idx]} WITH {tokens[idx + 2]}")
            idx += 3
        else:
            merged.append(tokens[idx])
            idx += 1
    return merged


def spdx_allowed(expr: Optional[str]) -> Tuple[bool, str]:
    """Return (is_allowed, reason) for an SPDX license expression."""
    if not expr or not expr.strip():
        return False, "missing SPDX license metadata"
    tokens = tokenize_spdx(expr)
    pos = [0]

    def parse_or() -> bool:
        val = parse_and()
        while pos[0] < len(tokens) and tokens[pos[0]] == "OR":
            pos[0] += 1
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_primary()
        while pos[0] < len(tokens) and tokens[pos[0]] == "AND":
            pos[0] += 1
            rhs = parse_primary()
            val = val and rhs
        return val

    def parse_primary() -> bool:
        if pos[0] >= len(tokens):
            raise ValueError(f"unexpected end of SPDX expression: {expr!r}")
        tok = tokens[pos[0]]
        if tok == "(":
            pos[0] += 1
            val = parse_or()
            if pos[0] >= len(tokens) or tokens[pos[0]] != ")":
                raise ValueError(f"unmatched '(' in SPDX expression: {expr!r}")
            pos[0] += 1
            return val
        if tok in ("AND", "OR", ")"):
            raise ValueError(f"unexpected token {tok!r} in SPDX expression: {expr!r}")
        pos[0] += 1
        return tok in ALLOWED_LICENSES

    try:
        ok = parse_or()
        if pos[0] != len(tokens):
            return False, f"unexpected trailing token {tokens[pos[0]]!r} in {expr!r}"
    except ValueError as exc:
        return False, str(exc)

    if ok:
        return True, "ok"
    return False, f"license {expr!r} is not satisfied by the permissive allow-list"


def load_metadata(manifest_path: Optional[Path]) -> dict:
    cmd = ["cargo", "metadata", "--locked", "--format-version", "1"]
    if manifest_path is not None:
        cmd.extend(["--manifest-path", str(manifest_path)])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.exit(f"error: {' '.join(cmd)} failed with exit code {proc.returncode}")
    return json.loads(proc.stdout)


def collect_third_party_packages(meta: dict) -> List[dict]:
    """Return sorted third-party normal-dependency packages for ROOT_PACKAGES."""
    packages_by_id: Dict[str, dict] = {pkg["id"]: pkg for pkg in meta["packages"]}
    workspace_members: Set[str] = set(meta.get("workspace_members", []))
    nodes_by_id: Dict[str, dict] = {node["id"]: node for node in meta["resolve"]["nodes"]}

    roots = [
        pkg["id"]
        for pkg in meta["packages"]
        if pkg["id"] in workspace_members and pkg["name"] in ROOT_PACKAGES
    ]
    missing = set(ROOT_PACKAGES) - {packages_by_id[rid]["name"] for rid in roots}
    if missing:
        sys.exit(f"error: root workspace package(s) not found: {', '.join(sorted(missing))}")

    seen: Set[str] = set()
    queue: collections.deque = collections.deque(roots)
    while queue:
        pid = queue.popleft()
        if pid in seen:
            continue
        seen.add(pid)
        node = nodes_by_id.get(pid)
        if node is None:
            continue
        for dep in node.get("deps", []):
            dep_kinds = dep.get("dep_kinds", [])
            # Include only normal dependencies (kind is null/None).
            # Empty dep_kinds falls back to include for older metadata compatibility.
            is_normal = (not dep_kinds) or any(dk.get("kind") is None for dk in dep_kinds)
            if is_normal:
                dep_id = dep["pkg"]
                if dep_id not in seen:
                    queue.append(dep_id)

    third_party = [
        packages_by_id[pid]
        for pid in seen
        if pid not in workspace_members
    ]
    third_party.sort(key=lambda p: (p["name"].lower(), p["version"]))
    return third_party


def find_notice_files(pkg: dict) -> List[Path]:
    pkg_dir = Path(pkg["manifest_path"]).resolve().parent
    files: List[Path] = []
    if pkg_dir.is_dir():
        for entry in sorted(pkg_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and NOTICE_FILE_RE.match(entry.name):
                files.append(entry)
    license_file = pkg.get("license_file")
    if license_file:
        lf_path = (pkg_dir / license_file).resolve()
        if lf_path.is_file() and lf_path not in files:
            files.insert(0, lf_path)
    return files


def render_notices(packages: List[dict]) -> str:
    lines: List[str] = [
        "THIRD-PARTY SOFTWARE NOTICES AND LICENSES",
        "=========================================",
        "",
        "The mpidbg and mpidbg-daemon binaries statically link the following",
        "third-party Rust crates. Each crate remains subject to its own license",
        "terms listed below.",
        "",
        f"Total third-party crates: {len(packages)}",
        "",
        "Summary",
        "-------",
    ]
    name_w = max((len(f"{p['name']} {p['version']}") for p in packages), default=10)
    lic_w = max((len(p.get("license") or "NONE") for p in packages), default=7)
    lines.append(f"{'Crate':<{name_w}}  {'License':<{lic_w}}  Repository")
    lines.append(f"{'-' * name_w}  {'-' * lic_w}  {'-' * 40}")
    for p in packages:
        label = f"{p['name']} {p['version']}"
        lic = p.get("license") or "NONE"
        repo = p.get("repository") or ""
        lines.append(f"{label:<{name_w}}  {lic:<{lic_w}}  {repo}".rstrip())

    lines.extend(["", "Full License Texts", "------------------", ""])
    for p in packages:
        header = f"=== {p['name']} {p['version']} ==="
        lines.append(header)
        lines.append(f"License: {p.get('license') or 'NONE'}")
        if p.get("repository"):
            lines.append(f"Repository: {p['repository']}")
        notice_files = find_notice_files(p)
        if not notice_files:
            lines.append(
                "(No separate LICENSE/NOTICE file was packaged in the crate archive; "
                "declared SPDX license applies.)"
            )
            lines.append("")
            continue
        for nf in notice_files:
            lines.append(f"--- {nf.name} ---")
            text = nf.read_text(encoding="utf-8", errors="replace").rstrip()
            lines.append(text)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="path to workspace Cargo.toml (default: current directory)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output path for THIRD_PARTY_NOTICES",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate licenses only (do not require --out)",
    )
    args = parser.parse_args()

    if not args.check and args.out is None:
        parser.error("either --out PATH or --check is required")

    meta = load_metadata(args.manifest_path)
    packages = collect_third_party_packages(meta)

    failures: List[str] = []
    for pkg in packages:
        ok, reason = spdx_allowed(pkg.get("license"))
        if not ok:
            failures.append(
                f"  - {pkg['name']} {pkg['version']}: {reason}"
            )

    if failures:
        sys.stderr.write("error: disallowed or missing third-party crate license(s):\n")
        sys.stderr.write("\n".join(failures) + "\n")
        sys.exit(1)

    print(
        f"OK: validated {len(packages)} third-party crate(s) linked into "
        f"{', '.join(ROOT_PACKAGES)}"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_notices(packages), encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
