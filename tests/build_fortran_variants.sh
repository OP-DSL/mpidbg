#!/usr/bin/env bash
# Builds tests/mpi_fixtures/bin/fortran_deep_<compiler> for every Fortran compiler available here.
# cl: gfortran (mpifort), ifx and nvfortran through Open MPI's mpifort (OMPI_FC). Cray PE: ftn.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/mpi_fixtures"
mkdir -p bin
SRC=fortran_deep.f90
built=()
mod_dir() { local d="bin/mod_$1"; mkdir -p "$d"; echo "$d"; }
if [ -n "${CRAYPE_VERSION:-}" ]; then
    ftn -g -O0 -J"$(mod_dir crayftn)" -o bin/fortran_deep_crayftn "$SRC" 2>/dev/null && built+=(crayftn)
else
    MPIFORT="$(command -v mpifort || true)"
    if [ -n "$MPIFORT" ]; then
        OMPI_FC=gfortran "$MPIFORT" -g -O0 -J"$(mod_dir gfortran)" -o bin/fortran_deep_gfortran "$SRC" && built+=(gfortran)
        if command -v ifx >/dev/null 2>&1; then
            OMPI_FC=ifx "$MPIFORT" -g -O0 -module "$(mod_dir ifx)" -o bin/fortran_deep_ifx "$SRC" && built+=(ifx)
        fi
        NVF="${NVFORTRAN:-$(command -v nvfortran || ls /home/shared/software/nvhpc/Linux_x86_64/*/compilers/bin/nvfortran 2>/dev/null | tail -1)}"
        if [ -n "$NVF" ] && [ -x "$NVF" ]; then
            # Open MPI's generated mpif-sizeof.h (MPI_SIZEOF, >7-D arrays) is gfortran-specific and
            # rejected by nvfortran: compile against a local mpif.h without it, link via --showme.
            INC="$(cd "$(dirname "$MPIFORT")/../include" && pwd)"
            NVI="$(mod_dir nvfortran)"
            grep -v "mpif-sizeof.h" "$INC/mpif.h" > "$NVI/mpif.h"
            # shellcheck disable=SC2046
            "$NVF" -g -O0 -module "$NVI" -I"$NVI" -o bin/fortran_deep_nvfortran "$SRC" \
                $("$MPIFORT" --showme:link) && built+=(nvfortran)
        fi
    fi
fi
echo "built: ${built[*]:-none}"
