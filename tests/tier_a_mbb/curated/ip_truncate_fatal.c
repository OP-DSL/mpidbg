/* Send 16 ints into a 4-int Recv (MPI_ERR_TRUNCATE) after the application installed MPI_ERRORS_ARE_FATAL itself
   (BUG-017: this used to replace the tracker's error trap, and the run was reported as completed)
   BEGIN_MBB_HEADER
    $ mpirun -np 2 ${EXE}
    | ERROR: InvalidParam
   END_MBB_HEADER */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int buf[16] = {0};
    (void)size;
    if (rank==0) MPI_Send(buf,16,MPI_INT,1,0,MPI_COMM_WORLD);
    else MPI_Recv(buf,4,MPI_INT,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE); /* MBIERROR */
    MPI_Finalize();
    return 0;
}
