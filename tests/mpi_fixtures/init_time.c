#define _POSIX_C_SOURCE 200809L
/* Start-up baseline: wall time spent in MPI_Init on rank 0 (no debugger). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    double t0 = now();
    MPI_Init(&argc, &argv);
    double t1 = now();
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double mx; double d = t1 - t0;
    MPI_Reduce(&d, &mx, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double ts = getenv("INIT_T0") ? atof(getenv("INIT_T0")) : t0, ld = t0 - ts, ldmax;
    MPI_Reduce(&ld, &ldmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("main reached %.2f s after INIT_T0 (max over ranks); MPI_Init max %.2f s (rank0 %.2f s)\n", ldmax, mx, d);
    MPI_Finalize();
    return 0;
}
