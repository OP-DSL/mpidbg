/* Scale benchmark workload: every rank does a little compute, rank (size-1) then stalls outside MPI
 * while all other ranks wait in MPI_Barrier. Gives a divergent stack tree and a known hang. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static double work(int n) {
    double s = 0;
    for (int i = 1; i <= n; ++i) s += 1.0 / i;
    return s;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int stall = (argc > 1) ? atoi(argv[1]) : 120;
    double v = work(1000 + rank);
    double sum = 0;
    MPI_Allreduce(&v, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == size - 1) sleep(stall); /* the straggler */
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return sum > 0 ? 0 : 1;
}
