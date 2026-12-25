/* Rank 1 spins forever in a compute loop; the others wait in MPI_Barrier. */
#include <mpi.h>
volatile long g_work = 0;
__attribute__((noinline)) void spin_forever(void) { for (;;) g_work++; }
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 1) spin_forever();
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
