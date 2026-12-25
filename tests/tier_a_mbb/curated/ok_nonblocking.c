/* Isend/Irecv + Waitall
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | OK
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
    int o=rank^1, in=-1; MPI_Request q[2];
    MPI_Irecv(&in,1,MPI_INT,o,5,MPI_COMM_WORLD,&q[0]);
    MPI_Isend(&rank,1,MPI_INT,o,5,MPI_COMM_WORLD,&q[1]);
    MPI_Waitall(2,q,MPI_STATUSES_IGNORE);
    MPI_Finalize();
    return 0;
}
