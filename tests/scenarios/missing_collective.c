/* Rank 3 skips the MPI_Allreduce and waits in MPI_Barrier instead: mismatched collectives. */
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, v = 1, sum = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 3) MPI_Allreduce(&v, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
