/* WI-028 fixture: data watchpoints. `counter` (global) changes on every rank, `guard` (global) is
 * "corrupted" on rank 2 only, and `acc` (a local of work()) goes out of scope on return. */
#include <mpi.h>
#include <unistd.h>

int counter = 0;
int guard = 0;

static int work(int rank) {
    int acc = 0;
    for (int i = 0; i < 5; i++) {
        acc += i;
        counter++;
    }
    if (rank == 2) guard = 99;
    return acc;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int r = work(rank);
    MPI_Barrier(MPI_COMM_WORLD);
    sleep(2 + r - r);
    MPI_Finalize();
    return 0;
}
