/* MPI_Sendrecv with the same buffer for send and receive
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
    (void)buf; (void)size;
    int peer = 1 - rank;
    MPI_Sendrecv(buf,4,MPI_INT,peer,0,buf,4,MPI_INT,peer,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
