/* WI-012 fixture: barrierpoints (skewed arrival), tracepoints (100 iterations) and conditional
 * breakpoints. Compute time is measured around the work only (excluding the traced line), so a
 * tracepoint's cost "outside the traced line" can be compared against an untraced run. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double work(int n) {
    volatile double acc = 0.0;
    for (int k = 0; k < n; ++k) {
        acc += (double)k * 1.0e-9;
    }
    return acc;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int skew = 0, iters = 100, work_n = 2000000;
    const char *timing_file = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--skew") == 0) {
            skew = 1;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--work") == 0 && i + 1 < argc) {
            work_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--timing") == 0 && i + 1 < argc) {
            timing_file = argv[++i];
        }
    }

    if (skew) {
        usleep((useconds_t)rank * 50000u);
    }
    int arrived_rank = rank; /* BARRIER_LINE */
    (void)arrived_rank;

    double compute = 0.0;
    double val = 0.0;
    double *per_iter = (double *)calloc((size_t)(iters > 0 ? iters : 1), sizeof(double));
    for (int i = 0; i < iters; ++i) {
        double t0 = MPI_Wtime();
        val += work(work_n);
        per_iter[i] = MPI_Wtime() - t0;
        compute += per_iter[i];
        int traced_i = i; /* TRACE_LINE */
        (void)traced_i;
    }

    /* Median per-iteration compute time is robust to sporadic preemption on shared nodes; report
     * the slowest rank's median (and total compute) for the tracepoint-overhead comparison. */
    qsort(per_iter, (size_t)iters, sizeof(double), cmp_double);
    double median = iters > 0 ? per_iter[iters / 2] : 0.0;
    double max_compute = 0.0, max_median = 0.0;
    MPI_Reduce(&compute, &max_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&median, &max_median, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0 && timing_file != NULL) {
        FILE *f = fopen(timing_file, "w");
        if (f != NULL) {
            fprintf(f, "%.9f %.6f\n", max_median, max_compute);
            fclose(f);
        }
    }
    free(per_iter);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return val >= 0.0 ? 0 : 1;
}
