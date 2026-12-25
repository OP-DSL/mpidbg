/* Bcast MPI_INT vs MPI_DOUBLE
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: GlobalParameterMismatch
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
    double d = 1.0;
    if (rank==0) MPI_Bcast(buf,2,MPI_INT,0,MPI_COMM_WORLD); /* MBIERROR */
    else MPI_Bcast(&d,1,MPI_DOUBLE,0,MPI_COMM_WORLD); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
