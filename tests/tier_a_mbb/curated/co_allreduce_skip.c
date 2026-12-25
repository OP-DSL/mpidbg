/* rank 3 skips Allreduce and waits in Barrier
   BEGIN_MBB_HEADER
    $ mpirun -np 4 ${EXE}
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
    int s; if (rank != 3) MPI_Allreduce(&rank,&s,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD); /* MBIERROR */
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
