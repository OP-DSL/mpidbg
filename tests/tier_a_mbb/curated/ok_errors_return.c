/* The application asks for MPI_ERRORS_RETURN, checks the return code of a truncated receive and carries on: the
   tracker's error trap must not take that over (BUG-017 passes MPI_ERRORS_ARE_FATAL through to the trap, nothing else)
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | OK
   END_MBB_HEADER */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int buf[16] = {0};
    if (rank == 0) {
        MPI_Send(buf, 16, MPI_INT, 1, 0, MPI_COMM_WORLD);
    } else {
        int rc = MPI_Recv(buf, 4, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (rc == MPI_SUCCESS) { fprintf(stderr, "expected a truncation error\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
    }
    MPI_Finalize();
    return 0;
}
