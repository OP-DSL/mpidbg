/* rank 0 blocks in Barrier, rank 1 in Recv
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: CallOrdering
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
    if (rank==0) MPI_Barrier(MPI_COMM_WORLD); /* MBIERROR */
    else MPI_Recv(&val,1,MPI_INT,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
