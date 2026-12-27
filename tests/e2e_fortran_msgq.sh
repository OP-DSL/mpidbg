#!/usr/bin/env bash
# End-to-end verification for WI-092 & WI-099: Fortran PMPI coverage in msgq_tracker.c
# Verifies:
#   - `use mpi`: p2p deadlock, incomplete collective, collective call-site mismatch,
#     MPI_Probe, MPI_Sendrecv_replace, MPI_Scan, MPI_Exscan, MPI_Reduce_scatter_block,
#     collective MPI-IO, one-sided RMA, persistent requests, single comm registration,
#     MPI_STATUS_IGNORE / MPI_STATUSES_IGNORE / MPI_IN_PLACE / Wait / Test, and zero FPs.
#   - `use mpi_f08`: p2p deadlock, persistent deadlock, RMA trap, _f08 communicator
#     constructors + single registration, MPI_Status_f082c, _f08ts_ symbols, and zero FPs.
#   - 8-byte default INTEGER (-fdefault-integer-8 / -s integer64) clean refusal on 4-byte MPI_Fint.
set -euo pipefail
if [ "${SLURM_PROCID:-0}" != "0" ]; then exit 0; fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cargo build --bins
export TMPDIR="${PWD}/target/tmp"; mkdir -p "${TMPDIR}"

# Pick Fortran MPI compiler (Cray `ftn` when CrayPE is loaded, else Open MPI / MPICH `mpifort`).
FC=""
for cand in "${MPIDBG_MPIFORT:-}" ftn mpifort mpif90; do
    if [ -n "${cand}" ] && command -v "${cand}" >/dev/null 2>&1; then
        FC="${cand}"
        break
    fi
done
if [ -z "${FC}" ]; then
    echo "SKIP: no Fortran MPI compiler (mpifort/mpif90/ftn) found"
    exit 0
fi

if command -v mpirun >/dev/null 2>&1; then
    if mpirun --help 2>&1 | grep -qi "open-mpi\|openmpi\|--mca"; then
        L2="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 2"
        L4="mpirun --mca ras ^slurm --mca plm isolated --oversubscribe -np 4"
    else
        L2="mpirun -np 2"
        L4="mpirun -np 4"
    fi
else
    L2="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 2"
    L4="srun --overlap --overcommit --cpu-bind=none ${MPIDBG_NESTED_SRUN_1N_EXTRA:-} -N 1 -n 4"
fi

W="$(mkdir -p target && mktemp -d "${PWD}/target/mpidbg-fortran-msgq.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "${W}"' EXIT

echo "=== Building Fortran PMPI fixtures with ${FC}"
"${FC}" -g -O0 -o "${W}/fortran_msgq_bugs" tests/mpi_fixtures/fortran_msgq_bugs.f90

echo "=== 1. Fortran (use mpi) point-to-point deadlock cycle"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/deadlock" \
    run --msgq -- ${L2} "${W}/fortran_msgq_bugs" deadlock > "${W}/deadlock.out" 2>&1 || true
grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/deadlock.out" || { cat "${W}/deadlock.out"; echo "FAIL: missing Fortran deadlock cycle"; exit 1; }
grep -q "0 -> 1 -> 0" "${W}/deadlock.out" || { cat "${W}/deadlock.out"; echo "FAIL: missing 0 -> 1 -> 0 cycle"; exit 1; }
grep -q "MPI_Recv" "${W}/deadlock.out" || { cat "${W}/deadlock.out"; echo "FAIL: missing MPI_Recv wait edge"; exit 1; }

echo "=== 2. Fortran (use mpi) INCOMPLETE COLLECTIVE (MPI_Barrier)"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/incomp" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" incomplete_coll > "${W}/incomp.out" 2>&1 || true
grep -q "INCOMPLETE COLLECTIVE" "${W}/incomp.out" || { cat "${W}/incomp.out"; echo "FAIL: missing INCOMPLETE COLLECTIVE"; exit 1; }
grep -q "MPI_Barrier" "${W}/incomp.out" || { cat "${W}/incomp.out"; echo "FAIL: missing MPI_Barrier in incomplete collective"; exit 1; }

echo "=== 3. Fortran (use mpi) COLLECTIVE CALL-SITE MISMATCH (MPI_Allreduce)"
./target/debug/mpidbg --agent --hang-timeout 4 -o "${W}/csite" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" coll_site > "${W}/csite.out" 2>&1 || true
grep -q "COLLECTIVE CALL-SITE MISMATCH" "${W}/csite.out" || { cat "${W}/csite.out"; echo "FAIL: missing COLLECTIVE CALL-SITE MISMATCH"; exit 1; }
grep -q "MPI_Allreduce" "${W}/csite.out" || { cat "${W}/csite.out"; echo "FAIL: missing MPI_Allreduce in call-site mismatch"; exit 1; }

echo "=== 4. Fortran (use mpi) MPI_Probe deadlock + MPI_STATUS_IGNORE"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/probe_dl" \
    run --msgq -- ${L2} "${W}/fortran_msgq_bugs" probe_deadlock > "${W}/probe_dl.out" 2>&1 || true
grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/probe_dl.out" || { cat "${W}/probe_dl.out"; echo "FAIL: missing MPI_Probe deadlock"; exit 1; }
grep -q "MPI_Probe" "${W}/probe_dl.out" || { cat "${W}/probe_dl.out"; echo "FAIL: missing MPI_Probe in deadlock"; exit 1; }

echo "=== 5. Fortran (use mpi) MPI_Sendrecv_replace deadlock"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/srr_dl" \
    run --msgq -- ${L2} "${W}/fortran_msgq_bugs" sendrecv_replace_deadlock > "${W}/srr_dl.out" 2>&1 || true
grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/srr_dl.out" || { cat "${W}/srr_dl.out"; echo "FAIL: missing MPI_Sendrecv_replace deadlock"; exit 1; }
grep -q "MPI_Sendrecv_replace" "${W}/srr_dl.out" || { cat "${W}/srr_dl.out"; echo "FAIL: missing MPI_Sendrecv_replace in deadlock"; exit 1; }

echo "=== 6. Fortran (use mpi) MPI_Scan, MPI_Exscan, MPI_Reduce_scatter_block"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/scan_inc" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" scan_incomplete > "${W}/scan_inc.out" 2>&1 || true
grep -q "INCOMPLETE COLLECTIVE" "${W}/scan_inc.out" || { cat "${W}/scan_inc.out"; echo "FAIL: missing MPI_Scan INCOMPLETE COLLECTIVE"; exit 1; }
grep -q "MPI_Scan" "${W}/scan_inc.out" || { cat "${W}/scan_inc.out"; echo "FAIL: missing MPI_Scan"; exit 1; }

./target/debug/mpidbg --agent --hang-timeout 4 -o "${W}/exscan_mm" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" exscan_mismatch > "${W}/exscan_mm.out" 2>&1 || true
grep -q "COLLECTIVE PARAMETER MISMATCH" "${W}/exscan_mm.out" || { cat "${W}/exscan_mm.out"; echo "FAIL: missing MPI_Exscan COLLECTIVE PARAMETER MISMATCH"; exit 1; }
grep -q "MPI_Exscan" "${W}/exscan_mm.out" || { cat "${W}/exscan_mm.out"; echo "FAIL: missing MPI_Exscan"; exit 1; }

./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/rs_inc" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" redscat_incomplete > "${W}/rs_inc.out" 2>&1 || true
grep -q "INCOMPLETE COLLECTIVE" "${W}/rs_inc.out" || { cat "${W}/rs_inc.out"; echo "FAIL: missing MPI_Reduce_scatter_block INCOMPLETE COLLECTIVE"; exit 1; }
grep -q "MPI_Reduce_scatter_block" "${W}/rs_inc.out" || { cat "${W}/rs_inc.out"; echo "FAIL: missing MPI_Reduce_scatter_block"; exit 1; }

echo "=== 7. Fortran (use mpi) collective MPI-IO (MPI_File_write_at_all)"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/fio_inc" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" file_io_incomplete "${W}/fio_inc.bin" > "${W}/fio_inc.out" 2>&1 || true
grep -q "INCOMPLETE COLLECTIVE" "${W}/fio_inc.out" || { cat "${W}/fio_inc.out"; echo "FAIL: missing MPI_File_write_at_all INCOMPLETE COLLECTIVE"; exit 1; }
grep -q "MPI_File_write_at_all" "${W}/fio_inc.out" || { cat "${W}/fio_inc.out"; echo "FAIL: missing MPI_File_write_at_all"; exit 1; }

echo "=== 8. Fortran (use mpi) one-sided RMA argument check (MPI_Put invalid target)"
./target/debug/mpidbg --agent --hang-timeout 5 -o "${W}/rma_bad" \
    run --msgq -- ${L2} "${W}/fortran_msgq_bugs" rma_bad_target > "${W}/rma_bad.out" 2>&1 || true
grep -q "invalid target rank 999" "${W}/rma_bad.out" || { cat "${W}/rma_bad.out"; echo "FAIL: missing Fortran RMA invalid target rank trap"; exit 1; }
grep -q "MPI_Put" "${W}/rma_bad.out" || { cat "${W}/rma_bad.out"; echo "FAIL: missing MPI_Put in RMA trap"; exit 1; }

echo "=== 9. Fortran (use mpi) persistent request deadlock (MPI_Recv_init + MPI_Start)"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/persist_dl" \
    run --msgq -- ${L2} "${W}/fortran_msgq_bugs" persist_deadlock > "${W}/persist_dl.out" 2>&1 || true
grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/persist_dl.out" || { cat "${W}/persist_dl.out"; echo "FAIL: missing Fortran persistent request deadlock"; exit 1; }
grep -q "0 -> 1 -> 0" "${W}/persist_dl.out" || { cat "${W}/persist_dl.out"; echo "FAIL: missing 0 -> 1 -> 0 cycle in persistent deadlock"; exit 1; }

echo "=== 9b. Fortran (use mpi) root-only MPI_IN_PLACE in an incomplete MPI_Gather is not a parameter mismatch"
./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/gather_ip" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" gather_inplace_hang > "${W}/gather_ip.out" 2>&1 || true
grep -q "INCOMPLETE COLLECTIVE: MPI_Gather" "${W}/gather_ip.out" || { cat "${W}/gather_ip.out"; echo "FAIL: missing incomplete MPI_Gather"; exit 1; }
if grep -q "COLLECTIVE PARAMETER MISMATCH" "${W}/gather_ip.out"; then
    cat "${W}/gather_ip.out"; echo "FAIL: Fortran MPI_IN_PLACE at the root was reported as a parameter mismatch"; exit 1
fi

echo "=== 10. Fortran (use mpi) single communicator registration + RMA window inspection"
cat > "${W}/comm_f90.dbg" <<'EOT'
set wait-timeout 3
continue
interrupt
comms
kill
quit
EOT
timeout 90 ./target/debug/mpidbg --batch -x "${W}/comm_f90.dbg" \
    run --msgq -- ${L2} "${W}/fortran_msgq_bugs" comm_check > "${W}/comm_f90.out" 2>&1 || true
grep -Fq "3 communicator(s):" "${W}/comm_f90.out" || { cat "${W}/comm_f90.out"; echo "FAIL: expected exactly 3 communicators (no double registration) for use mpi"; exit 1; }
[ "$(grep -cE '^[[:space:]]+f90_dup[[:space:]]+size' "${W}/comm_f90.out")" -eq 1 ] || { cat "${W}/comm_f90.out"; echo "FAIL: f90_dup was not registered exactly once"; exit 1; }
grep -Fq "1 RMA window(s):" "${W}/comm_f90.out" || { cat "${W}/comm_f90.out"; echo "FAIL: expected 1 RMA window for use mpi"; exit 1; }
grep -Fq "f90_win" "${W}/comm_f90.out" || { cat "${W}/comm_f90.out"; echo "FAIL: missing f90_win name"; exit 1; }

echo "=== 11. Fortran (use mpi) valid program covering all families + MPI_STATUS_IGNORE + MPI_IN_PLACE + Wait/Test"
./target/debug/mpidbg --agent --hang-timeout 10 -o "${W}/valid" \
    run --msgq -- ${L4} "${W}/fortran_msgq_bugs" valid "${W}/valid_io.bin" > "${W}/valid.out" 2>&1
grep -q 'Outcome.*`completed`' "${W}/valid.out" || { cat "${W}/valid.out"; echo "FAIL: valid Fortran run did not complete cleanly"; exit 1; }
if grep -qE "DEADLOCK:|INCOMPLETE COLLECTIVE|COLLECTIVE CALL-SITE MISMATCH|COLLECTIVE PARAMETER MISMATCH|WRONG-ROUND|DATATYPE MISMATCH" "${W}/valid.out"; then
    cat "${W}/valid.out"
    echo "FAIL: false positive diagnostic on valid Fortran MPI program"
    exit 1
fi

F08_SKIPPED=0
echo "=== 12. Fortran 2008 (use mpi_f08) full coverage (if supported by ${FC})"
if "${FC}" -g -O0 -o "${W}/fortran_f08_deadlock" tests/mpi_fixtures/fortran_f08_deadlock.f90 2>"${W}/f08_build.err"; then
    if nm -u "${W}/fortran_f08_deadlock" 2>/dev/null | grep -q "_f08ts_"; then
        echo "  (confirmed _f08ts_ symbols imported by fortran_f08_deadlock)"
    fi

    echo "  12a. mpi_f08 p2p deadlock"
    ./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/f08_dl" \
        run --msgq -- ${L2} "${W}/fortran_f08_deadlock" deadlock > "${W}/f08_dl.out" 2>&1 || true
    grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/f08_dl.out" || { cat "${W}/f08_dl.out"; echo "FAIL: missing mpi_f08 deadlock cycle"; exit 1; }
    grep -q "0 -> 1 -> 0" "${W}/f08_dl.out" || { cat "${W}/f08_dl.out"; echo "FAIL: missing mpi_f08 0 -> 1 -> 0 cycle"; exit 1; }

    echo "  12b. mpi_f08 persistent request deadlock + MPI_STATUS_IGNORE"
    ./target/debug/mpidbg --agent --hang-timeout 3 -o "${W}/f08_pdl" \
        run --msgq -- ${L2} "${W}/fortran_f08_deadlock" persist_deadlock > "${W}/f08_pdl.out" 2>&1 || true
    grep -q "DEADLOCK: 2 ranks can never proceed" "${W}/f08_pdl.out" || { cat "${W}/f08_pdl.out"; echo "FAIL: missing mpi_f08 persistent deadlock"; exit 1; }

    echo "  12c. mpi_f08 RMA argument check (MPI_Win_allocate + MPI_Put invalid target)"
    ./target/debug/mpidbg --agent --hang-timeout 5 -o "${W}/f08_rma" \
        run --msgq -- ${L2} "${W}/fortran_f08_deadlock" rma_bad_target > "${W}/f08_rma.out" 2>&1 || true
    grep -q "invalid target rank 999" "${W}/f08_rma.out" || { cat "${W}/f08_rma.out"; echo "FAIL: missing mpi_f08 RMA trap"; exit 1; }

    echo "  12d. mpi_f08 communicator constructors + single registration + RMA window"
    timeout 90 ./target/debug/mpidbg --batch -x "${W}/comm_f90.dbg" \
        run --msgq -- ${L2} "${W}/fortran_f08_deadlock" comm_check > "${W}/comm_f08.out" 2>&1 || true
    grep -Fq "3 communicator(s):" "${W}/comm_f08.out" || { cat "${W}/comm_f08.out"; echo "FAIL: expected exactly 3 communicators (no double registration) for use mpi_f08"; exit 1; }
    [ "$(grep -cE '^[[:space:]]+f08_dup[[:space:]]+size' "${W}/comm_f08.out")" -eq 1 ] || { cat "${W}/comm_f08.out"; echo "FAIL: f08_dup was not registered exactly once"; exit 1; }
    grep -Fq "1 RMA window(s):" "${W}/comm_f08.out" || { cat "${W}/comm_f08.out"; echo "FAIL: expected 1 RMA window for use mpi_f08"; exit 1; }
    grep -Fq "f08_win" "${W}/comm_f08.out" || { cat "${W}/comm_f08.out"; echo "FAIL: missing f08_win name"; exit 1; }

    echo "  12e. mpi_f08 valid program (MPI_Status_f082c, MPI_STATUS_IGNORE, MPI_IN_PLACE, Wait/Test, all families)"
    ./target/debug/mpidbg --agent --hang-timeout 10 -o "${W}/f08_ok" \
        run --msgq -- ${L4} "${W}/fortran_f08_deadlock" valid "${W}/f08_io.bin" > "${W}/f08_ok.out" 2>&1
    grep -q 'Outcome.*`completed`' "${W}/f08_ok.out" || { cat "${W}/f08_ok.out"; echo "FAIL: valid mpi_f08 run did not complete cleanly"; exit 1; }
    if grep -qE "DEADLOCK:|INCOMPLETE COLLECTIVE|COLLECTIVE CALL-SITE MISMATCH|COLLECTIVE PARAMETER MISMATCH|WRONG-ROUND|DATATYPE MISMATCH" "${W}/f08_ok.out"; then
        cat "${W}/f08_ok.out"
        echo "FAIL: false positive diagnostic on valid mpi_f08 program"
        exit 1
    fi
else
    echo "NOTE: ${FC} could not compile use mpi_f08 ($(head -n 1 "${W}/f08_build.err")); skipped mpi_f08 check"
    F08_SKIPPED=1
fi

echo "=== 13. 8-byte default INTEGER (-fdefault-integer-8 / -s integer64 / -i8 / -integer-size 64) ABI refusal check"
INT8_FLAG=""
for cand in "-fdefault-integer-8" "-s integer64" "-i8" "-integer-size 64"; do
    # shellcheck disable=SC2086
    if "${FC}" -g -O0 ${cand} -o "${W}/fortran_int8_check" tests/mpi_fixtures/fortran_int8_check.f90 2>"${W}/int8_build.err" \
        && ! grep -qiE "ignoring unknown option|unknown option|unrecognized" "${W}/int8_build.err"; then
        INT8_FLAG="${cand}"
        break
    fi
done
if [ -n "${INT8_FLAG}" ]; then
    echo "  (built fortran_int8_check with ${FC} ${INT8_FLAG})"
    if ./target/debug/mpidbg --agent --hang-timeout 5 -o "${W}/int8" \
        run --msgq -- ${L2} "${W}/fortran_int8_check" > "${W}/int8.out" 2>&1; then
        cat "${W}/int8.out"
        echo "FAIL: 8-byte default INTEGER binary was not refused on 4-byte MPI_Fint"
        exit 1
    fi
    grep -q "8-byte default INTEGER" "${W}/int8.out" || { cat "${W}/int8.out"; echo "FAIL: refusal message missing '8-byte default INTEGER'"; exit 1; }
    grep -q "MPI_Fint" "${W}/int8.out" || { cat "${W}/int8.out"; echo "FAIL: refusal message missing 'MPI_Fint'"; exit 1; }
    echo "  (refused cleanly: $(grep '8-byte default INTEGER' "${W}/int8.out" | head -1))"
else
    echo "NOTE: ${FC} did not accept -fdefault-integer-8, -s integer64, -i8, or -integer-size 64; skipped int8 refusal check"
fi

if [ "${F08_SKIPPED}" = 1 ]; then
    echo "=== WI-092/WI-099 E2E Fortran PMPI Coverage PASSED for use mpi / mpif.h (use mpi_f08 was NOT checked) ==="
else
    echo "=== WI-092/WI-099 E2E Fortran PMPI Coverage PASSED ==="
fi
