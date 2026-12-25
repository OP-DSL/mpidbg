/* Rank 1 fails an assert() -> SIGABRT; the others wait in a barrier. */
#include <assert.h>
#include <mpi.h>
__attribute__((noinline)) void check_invariant(int rank, int value) { assert(value >= 0 || rank != 1); }
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    check_invariant(rank, rank == 1 ? -5 : 5);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
