/* destination rank beyond the communicator (MPI_ERR_RANK)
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
    MPI_Send(&val,1,MPI_INT,size+1,0,MPI_COMM_WORLD); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
