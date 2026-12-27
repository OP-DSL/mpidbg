#!/usr/bin/env bash
# Post-mortem ELF core-file triage E2E test (`mpidbg core <exe> <core>...`).
# Uses `gdb --batch -ex generate-core-file` so valid ELF core dumps are written
# regardless of runner `ulimit -c` or `/proc/sys/kernel/core_pattern`.
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cargo build --bins

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-core-e2e.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT
fail() { echo "FAIL: $1"; tail -60 "${W}/$2.out"; exit 1; }

cat > "${W}/core_app.c" <<'C'
#include <stdio.h>
#include <stdlib.h>

__attribute__((noinline))
static void worker_wait(int rank, int iter) {
    volatile int local_iter = iter + rank;
    (void)local_iter;
}

__attribute__((noinline))
static void crash_here(int rank) {
    int bad_idx = 999;
    int arr[4] = {10, 20, 30, 40};
    volatile int *p = NULL;
    (void)bad_idx;
    (void)arr;
    (void)rank;
    *p = 42;
}

int main(int argc, char **argv) {
    int rank = (argc > 1) ? atoi(argv[1]) : 0;
    if (rank == 3) {
        crash_here(rank);
    } else {
        worker_wait(rank, 7);
    }
    return 0;
}
C

${CC:-cc} -g -O0 -fno-omit-frame-pointer -o "${W}/core_app" "${W}/core_app.c"
mkdir -p "${W}/cores"

echo "=== Generating 4 ELF core files via gdb generate-core-file"
for r in 0 1 2; do
    gdb --batch \
        -ex "break worker_wait" \
        -ex "run ${r}" \
        -ex "generate-core-file ${W}/cores/core.${r}" \
        "${W}/core_app" > "${W}/gen_${r}.log" 2>&1 || { cat "${W}/gen_${r}.log"; exit 1; }
done
gdb --batch \
    -ex "run 3" \
    -ex "generate-core-file ${W}/cores/core.3" \
    "${W}/core_app" > "${W}/gen_3.log" 2>&1 || { cat "${W}/gen_3.log"; exit 1; }
# Non-core decoy file inside the core directory must be ignored.
echo "ignore me" > "${W}/cores/notes.txt"

echo "=== Suite 1: explicit core list via --batch"
cat > "${W}/batch.dbg" <<'EOF'
ranks
focus $all
stree
why-diverged
[3] locals
print rank
[3] x/4dw &arr[0]
-continue
-next
-assign rank = 5
quit
EOF
timeout 60 ./target/debug/mpidbg --batch -x "${W}/batch.dbg" core \
    "${W}/core_app" "${W}/cores/core.0" "${W}/cores/core.1" "${W}/cores/core.2" "${W}/cores/core.3" \
    > "${W}/s1.out" 2>&1 || fail "explicit core batch failed" s1
grep -q 'SIGSEGV' "${W}/s1.out" || fail "missing SIGSEGV in ranks output" s1
grep -q 'worker_wait' "${W}/s1.out" || fail "missing worker_wait in stree" s1
grep -q 'crash_here' "${W}/s1.out" || fail "missing crash_here in stree" s1
grep -q 'bad_idx' "${W}/s1.out" || fail "missing bad_idx in [3] locals" s1
grep -q '999' "${W}/s1.out" || fail "missing bad_idx=999 value" s1
grep -q '10' "${W}/s1.out" && grep -q '40' "${W}/s1.out" || fail "missing examine arr values" s1
grep -q 'read-only' "${W}/s1.out" || fail "missing read-only error for mutating/exec command" s1
echo "  ok: ranks, stree, why-diverged, locals, print, examine, and read-only guards verified"

echo "=== Suite 2: directory discovery (ignoring notes.txt)"
printf 'ranks\nfocus $all\nstree\nquit\n' > "${W}/dir.dbg"
timeout 60 ./target/debug/mpidbg --batch -x "${W}/dir.dbg" core \
    "${W}/core_app" "${W}/cores" > "${W}/s2.out" 2>&1 || fail "directory core batch failed" s2
grep -q '\[0-2\]' "${W}/s2.out" || fail "expected ranks [0-2] grouped in worker_wait" s2
grep -q '\[3\]' "${W}/s2.out" || fail "expected rank [3] in crash_here" s2
grep -q 'crash_here' "${W}/s2.out" || fail "missing crash_here in directory stree" s2
echo "  ok: directory discovery loaded 4 cores and ignored notes.txt"

echo "=== Suite 3: --offline --agent post-mortem digest"
timeout 60 ./target/debug/mpidbg --offline --agent -o "${W}/core_rep" core \
    "${W}/core_app" "${W}/cores" > "${W}/s3.out" 2>&1 || fail "offline agent core failed" s3
for ext in md json html; do
    [ -s "${W}/core_rep.${ext}" ] || fail "missing core_rep.${ext}" s3
done
grep -q 'SIGSEGV' "${W}/core_rep.md" || fail "missing SIGSEGV in agent digest" s3
grep -q 'crash_here' "${W}/core_rep.md" || fail "missing crash_here in agent digest" s3
echo "  ok: --offline --agent produced md/json/html reports with SIGSEGV and crash_here"

echo "=== Suite 4: mpidbg session start --core"
SID="core-e2e-$$"
timeout 60 ./target/debug/mpidbg session start --core --id "${SID}" -- "${W}/core_app" "${W}/cores" > "${W}/s4.out" 2>&1 || fail "session start --core failed" s4
timeout 30 ./target/debug/mpidbg session exec --id "${SID}" "stree" >> "${W}/s4.out" 2>&1 || { ./target/debug/mpidbg session stop --id "${SID}" >/dev/null 2>&1 || true; fail "session exec stree failed" s4; }
timeout 30 ./target/debug/mpidbg session exec --id "${SID}" "[3] disas 4" >> "${W}/s4.out" 2>&1 || { ./target/debug/mpidbg session stop --id "${SID}" >/dev/null 2>&1 || true; fail "session exec disas failed" s4; }
timeout 30 ./target/debug/mpidbg session exec --id "${SID}" "[3] regs sp" >> "${W}/s4.out" 2>&1 || { ./target/debug/mpidbg session stop --id "${SID}" >/dev/null 2>&1 || true; fail "session exec regs failed" s4; }
timeout 30 ./target/debug/mpidbg session stop --id "${SID}" >> "${W}/s4.out" 2>&1 || fail "session stop failed" s4
grep -q 'crash_here' "${W}/s4.out" || fail "missing crash_here in session stree" s4
grep -q '=>' "${W}/s4.out" || fail "missing => in session [3] disas 4" s4
grep -Eq '(rsp|sp) +(=|\(differs\))' "${W}/s4.out" || fail "missing stack pointer in session [3] regs sp" s4
echo "  ok: persistent core session stree, disas, regs, and stop verified"

echo "=== Core-file triage E2E PASSED ==="
