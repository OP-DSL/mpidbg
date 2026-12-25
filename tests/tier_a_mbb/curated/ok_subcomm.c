/* Comm_split then collective on each half
   BEGIN_MBB_HEADER
    $ mpirun -np 4 ${EXE}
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
    MPI_Comm c; MPI_Comm_split(MPI_COMM_WORLD,rank%2,rank,&c);
    int s; MPI_Allreduce(&rank,&s,1,MPI_INT,MPI_SUM,c);
    MPI_Comm_free(&c);
    MPI_Finalize();
    return 0;
}
