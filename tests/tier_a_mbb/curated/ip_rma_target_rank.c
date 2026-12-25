/* MPI_Get with target rank -1 on a window (silently ignored by the library)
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
    MPI_Win_create(buf,sizeof buf,sizeof(int),MPI_INFO_NULL,MPI_COMM_WORLD,&w);
    MPI_Win_fence(0,w);
    int tmp[4];
    MPI_Get(tmp,4,MPI_INT,-1,0,4,MPI_INT,w); /* MBIERROR */
    MPI_Win_fence(0,w);
    MPI_Win_free(&w);
    MPI_Finalize();
    return 0;
}
