/* Rank 3 divides by zero (SIGFPE); the others wait in a barrier. */
#include <mpi.h>
volatile int g_zero = 0;
__attribute__((noinline)) int ratio(int rank) { return rank == 3 ? 100 / g_zero : 100 / (rank + 1); }
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int r = ratio(rank);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return r < 0;
}
