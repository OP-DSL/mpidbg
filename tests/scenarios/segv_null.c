/* Rank 2 writes through a NULL pointer after a barrier; the others wait in a second barrier. */
#include <mpi.h>
volatile int *g_ptr = 0;
__attribute__((noinline)) void corrupt(int rank) { if (rank == 2) *g_ptr = 42; }
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Barrier(MPI_COMM_WORLD);
    corrupt(rank);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
