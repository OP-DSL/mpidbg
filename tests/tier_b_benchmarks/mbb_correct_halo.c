/*
 * Tier-A MBB Ground-Truth True-Negative Test: Correct 1D Ring Exchange
 * BEGIN_MBB_HEADER
 *   @requires_processes 4
 *   @error_label CORRECT
 * END_MBB_HEADER
 */
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int send_val = rank * 10;
    int recv_val = -1;
    int right = (rank + 1) % size;
    int left = (rank + size - 1) % size;
    MPI_Sendrecv(&send_val, 1, MPI_INT, right, 7,
                 &recv_val, 1, MPI_INT, left, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
