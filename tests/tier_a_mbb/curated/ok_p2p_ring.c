/* ring of Sendrecv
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
    int r; MPI_Sendrecv(&rank,1,MPI_INT,(rank+1)%size,0,&r,1,MPI_INT,(rank+size-1)%size,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    MPI_Finalize();
    return 0;
}
