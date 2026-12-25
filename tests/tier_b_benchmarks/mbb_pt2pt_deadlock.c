/*
 * Tier-A MBB Ground-Truth Test: Point-to-Point Tag Mismatch Deadlock
 * BEGIN_MBB_HEADER
 *   @requires_processes 2
 *   @error_label CallOrdering-unmatched-mpi_recv-tag
 * END_MBB_HEADER
 */
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int val = 42;
    if (rank == 0) {
        MPI_Send(&val, 1, MPI_INT, 1, /*tag=*/10, MPI_COMM_WORLD);
        MPI_Recv(&val, 1, MPI_INT, 1, /*tag=*/20, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else if (rank == 1) {
        /* BUG: waits for tag 99 instead of tag 10 */
        MPI_Recv(&val, 1, MPI_INT, 0, /*tag=*/99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(&val, 1, MPI_INT, 0, /*tag=*/20, MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return 0;
}
