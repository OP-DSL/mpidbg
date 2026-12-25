/* send with tag MPI_TAG_UB+1: Open MPI hangs instead of failing
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: InvalidParam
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
    int *ub, flag;
    MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &flag);
    (void)buf; (void)size;
    if (rank == 0) MPI_Recv(buf,1,MPI_INT,1,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    if (rank == 1) MPI_Send(buf,1,MPI_INT,0,*ub + 1,MPI_COMM_WORLD); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
