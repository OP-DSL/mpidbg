/* both ranks Recv first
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
    int o=rank^1;
    MPI_Recv(&val,1,MPI_INT,o,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE); /* MBIERROR */
    MPI_Send(&val,1,MPI_INT,o,0,MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
