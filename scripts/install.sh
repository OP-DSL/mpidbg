#!/usr/bin/env bash
# Install mpidbg binaries and preload shims into a standard prefix layout:
#   <PREFIX>/bin/{mpidbg,mpidbg-daemon}
#   <PREFIX>/lib/mpidbg/{libmpidbg_crash_guard.so,libmpidbg_heap_tracker.so,libmpidbg_heap_tracker_static.a}
#
# Usage:
#   ./scripts/install.sh [PREFIX] [PROFILE]
#   ./scripts/install.sh /opt/software/mpidbg/0.1.0 release
#   ./scripts/install.sh ~/.local debug
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${1:-${HOME}/.local}"
PROFILE="${2:-release}"
SRC_DIR="${REPO_ROOT}/target/${PROFILE}"

for bin in mpidbg mpidbg-daemon; do
    if [ ! -x "${SRC_DIR}/${bin}" ]; then
        echo "error: ${SRC_DIR}/${bin} not found; build first with:" >&2
        if [ "${PROFILE}" = "release" ]; then
            echo "  cargo build --release --bins" >&2
        else
            echo "  cargo build --bins" >&2
        fi
        exit 1
    fi
done

install -d -m 0755 "${PREFIX}/bin" "${PREFIX}/lib/mpidbg"
install -m 0755 "${SRC_DIR}/mpidbg" "${PREFIX}/bin/mpidbg"
install -m 0755 "${SRC_DIR}/mpidbg-daemon" "${PREFIX}/bin/mpidbg-daemon"

for lib in libmpidbg_crash_guard.so libmpidbg_heap_tracker.so libmpidbg_heap_tracker_static.a; do
    # built by crates/mpidbg-daemon/build.rs next to the binaries; an install without them misses shims or static wrap
    if [ ! -f "${SRC_DIR}/${lib}" ]; then
        echo "error: ${SRC_DIR}/${lib} not found; the build did not produce it (is a C compiler installed?)" >&2
        exit 1
    fi
    install -m 0644 "${SRC_DIR}/${lib}" "${PREFIX}/lib/mpidbg/${lib}"
done

echo "Installed mpidbg (${PROFILE}) into ${PREFIX}"
echo "  binaries: ${PREFIX}/bin/{mpidbg,mpidbg-daemon}"
echo "  shims:    ${PREFIX}/lib/mpidbg/"
echo "Add ${PREFIX}/bin to PATH; compiled PMPI trackers cache in \${MPIDBG_CACHE_DIR:-\${XDG_CACHE_HOME:-\$HOME/.cache}/mpidbg}/msgq."
