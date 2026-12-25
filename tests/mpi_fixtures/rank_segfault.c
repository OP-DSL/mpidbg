#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static double compute_flux_cell(int rank, int crash_target) {
    double safe_val = (double)(rank + 1) * 3.14;
    if (rank == crash_target) {
        volatile double *null_flux_ptr = (volatile double *)0;
        *null_flux_ptr = safe_val; /* Intentional SIGSEGV on target rank */
    }
    return safe_val;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int crash_rank = (argc > 1) ? atoi(argv[1]) : (size - 1);
    MPI_Barrier(MPI_COMM_WORLD);
    double v = compute_flux_cell(rank, crash_rank);
    double global_v = 0.0;
    MPI_Allreduce(&v, &global_v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("rank_segfault survived (unexpected if crash_rank in range): sum=%f\n", global_v);
    }
    MPI_Finalize();
    return 0;
}
