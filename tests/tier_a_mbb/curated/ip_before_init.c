/* MPI_Comm_rank before MPI_Init
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: MissingCall
   END_MBB_HEADER */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); /* MBIERROR */
    MPI_Init(&argc, &argv);
    MPI_Finalize();
    return 0;
}
