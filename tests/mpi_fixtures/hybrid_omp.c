/* WI-016 fixture: hybrid MPI + OpenMP. Inside the parallel region the master thread calls
 * omp_marker() (breakpoint target) while the worker threads busy-loop in omp_work(), so a stop
 * shows main + N-1 OpenMP workers per rank. */
#define _DEFAULT_SOURCE
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static volatile double sink;

void omp_marker(int rank) {
    sink += (double)rank; /* MARKER_LINE */
}

static double omp_work(int tid, double seconds) {
    double t0 = omp_get_wtime();
    volatile double acc = 0.0;
    while (omp_get_wtime() - t0 < seconds) {
        for (int k = 0; k < 10000; ++k) {
            acc += (double)(k + tid) * 1.0e-9;
        }
    }
    return acc;
}

int main(int argc, char **argv) {
    int provided = 0, rank = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    alarm(60); /* never leak allocations if a test hangs */
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
#pragma omp barrier
        if (tid == 0) {
            usleep(300000); /* let workers enter omp_work() */
            omp_marker(rank);
        }
        double r = omp_work(tid, tid == 0 ? 0.1 : 2.0);
#pragma omp atomic
        sink += r;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("hybrid_omp done threads=%d\n", omp_get_max_threads());
    MPI_Finalize();
    return 0;
}
