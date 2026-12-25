#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double compute_step_residual(int rank, int step, int outlier_rank, int inject_nan) {
    double base = 1.0e-3 / (double)(step + 1) + 1.0e-5 * (double)rank;
    if (rank == outlier_rank && step == 2) {
        return inject_nan ? NAN : 1.0e9;
    }
    return base;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int outlier_rank = size / 2;
    int inject_nan = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--spike") == 0) {
            inject_nan = 0;
        } else if (strcmp(argv[i], "--outlier-rank") == 0 && i + 1 < argc) {
            outlier_rank = atoi(argv[++i]);
        }
    }

    double residual = 0.0;
    for (int step = 0; step < 4; ++step) {
        residual += compute_step_residual(rank, step, outlier_rank, inject_nan);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    double global_sum = 0.0;
    MPI_Reduce(&residual, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("rank_outlier finished: size=%d outlier_rank=%d global_sum=%g\n",
               size, outlier_rank, global_sum);
        fflush(stdout);
    }

    MPI_Finalize();
    return 0;
}
