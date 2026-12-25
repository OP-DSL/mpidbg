/* Rank 5 silently computes NaN; every rank stops at checkpoint() where the values can be compared. */
#include <math.h>
#include <mpi.h>
double g_resid;
__attribute__((noinline)) void checkpoint(void) { MPI_Barrier(MPI_COMM_WORLD); }
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double resid = 1.0e-6 * (rank + 1);
    if (rank == 5) resid = sqrt(-1.0 + rank * 0.0);
    g_resid = resid;
    checkpoint();
    MPI_Finalize();
    return 0;
}
