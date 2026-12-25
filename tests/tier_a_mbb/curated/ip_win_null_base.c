/* MPI_Win_create with a NULL base and a non-zero size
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
    MPI_Win w;
    MPI_Win_create(NULL,16*sizeof(int),sizeof(int),MPI_INFO_NULL,MPI_COMM_WORLD,&w); /* MBIERROR */
    MPI_Win_free(&w);
    MPI_Finalize();
    return 0;
}
