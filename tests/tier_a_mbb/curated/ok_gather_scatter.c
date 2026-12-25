/* Gather + Scatter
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
    int *a = malloc(size*sizeof(int)); int x;
    MPI_Gather(&rank,1,MPI_INT,a,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Scatter(a,1,MPI_INT,&x,1,MPI_INT,0,MPI_COMM_WORLD);
    free(a);
    MPI_Finalize();
    return 0;
}
