/* derived datatype used before MPI_Type_commit (MPI_ERR_TYPE)
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: InvalidParam
   END_MBB_HEADER */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int val = 42, buf[16] = {0};
    (void)val; (void)buf; (void)size;
    MPI_Datatype t; MPI_Type_contiguous(4,MPI_INT,&t);
    if (rank==0) MPI_Send(buf,1,t,1,0,MPI_COMM_WORLD); /* MBIERROR */
    else MPI_Recv(buf,4,MPI_INT,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    MPI_Finalize();
    return 0;
}
