/* Send MPI_INT, Recv MPI_DOUBLE of the same byte size (completes silently)
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: GlobalParameterMismatch
   END_MBB_HEADER */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int buf[16] = {0};
    (void)buf; (void)size;
    double d[2] = {0, 0};
    (void)d;
    if (rank == 0) MPI_Recv(d,2,MPI_DOUBLE,1,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE); /* MBIERROR */
    if (rank == 1) MPI_Send(buf,4,MPI_INT,0,0,MPI_COMM_WORLD); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
