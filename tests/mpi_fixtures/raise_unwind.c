/*
 * WI-073: a library that reports an error by unwinding it to main before the job aborts.
 *
 * PetscError() is called where an error is detected (validate_cell) and then once more by every caller on the way
 * up, as PETSc does; main finally calls MPI_Abort. By then the frame that found the problem, with its locals, is
 * gone: a digest that only sees the final failure names main. The first-raise breakpoint on PetscError keeps it.
 *
 *   raise_unwind            rank 1 finds cell type 9 (only 4 exist) in validate_cell: the error unwinds to main, abort
 *   raise_unwind --ok       no error: completes
 *   raise_unwind --handled  validate_cell raises the error, build_mesh handles it with a default cell and the job
 *                           completes: the stop at the raise must not be reported for a job that recovers
 */
#include <mpi.h>
#include <stdio.h>
#include <string.h>

static int g_rank;

/* the library's error function (a stand-in for PETSc's PetscError) */
int PetscError(int line, const char *func, const char *file, int code, const char *msg) {
    fprintf(stderr, "[%d] ERROR %d at %s:%d in %s: %s\n", g_rank, code, file, line, func, msg);
    fflush(stderr);
    return code;
}

#define CHECK(cond, msg) \
    do { if (!(cond)) return PetscError(__LINE__, __func__, __FILE__, 77, msg); } while (0)

static int validate_cell(int cell, int ntypes) {
    CHECK(cell < ntypes, "invalid cell type"); /* SITE:raise */
    return 0;
}

static int distribute(int cell) {
    int e = validate_cell(cell, 4);
    if (e) return PetscError(__LINE__, __func__, __FILE__, e, "error in validate_cell");
    return 0;
}

static int build_mesh(int cell, int handled) {
    int e = distribute(cell);
    if (e && handled) {
        fprintf(stderr, "[%d] build_mesh: cell type %d rejected, using the default\n", g_rank, cell);
        return distribute(2);
    }
    if (e) return PetscError(__LINE__, __func__, __FILE__, e, "error in distribute");
    return 0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int size, ok = 0, handled = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ok")) ok = 1;
        if (!strcmp(argv[i], "--handled")) handled = 1;
    }
    int cell = (g_rank == 1 && !ok) ? 9 : 2;
    int e = build_mesh(cell, handled);
    if (e) {
        PetscError(__LINE__, "main", __FILE__, e, "error in build_mesh");
        MPI_Abort(MPI_COMM_WORLD, e);
    }
    double one = 1.0, total = 0.0;
    MPI_Allreduce(&one, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (g_rank == 0) printf("raise_unwind: %d ranks, total %.0f\n", size, total);
    MPI_Finalize();
    return 0;
}
