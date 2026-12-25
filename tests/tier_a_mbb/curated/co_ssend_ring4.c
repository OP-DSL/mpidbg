/* ring of synchronous sends, nobody receives first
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
    MPI_Ssend(&val,1,MPI_INT,(rank+1)%size,0,MPI_COMM_WORLD); /* MBIERROR */
    MPI_Recv(&val,1,MPI_INT,(rank+size-1)%size,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    MPI_Finalize();
    return 0;
}
