/* Stepping regression fixture: rank 0 does extra work inside `if (rank == 0)` while the other
 * ranks go straight to MPI_Finalize, which cannot complete until rank 0 arrives. */
#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int total = 0;
    MPI_Reduce(&rank, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("sum %d\n", total);
        printf("of %d ranks\n", size);
    }
    MPI_Finalize();
    return 0;
}
