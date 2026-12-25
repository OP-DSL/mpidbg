/* WI-022 fixture: a late crash whose cause is an earlier, unrelated write.
 * Rank 2 overwrites table[3] in corrupt_table() (CORRUPT_LINE); several MPI collectives later, use_table()
 * indexes with it and segfaults (CRASH_LINE). Reverse execution from the crash should find the write. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int table[8] = {10, 11, 12, 13, 14, 15, 16, 17};
int sink = 0;

static void corrupt_table(int rank) {
    if (rank == 2) {
        table[3] = 0x7ffff000; /* CORRUPT_LINE */
    }
}

static int use_table(int k) {
    int *p = (int *)(long)table[k];
    return *p; /* CRASH_LINE */
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size, sum = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int i = 0; i < 3; i++) {
        MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        sink += sum;
    }
    corrupt_table(rank);
    for (int i = 0; i < 3; i++) {
        MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        sink += sum;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    printf("rank %d done %d\n", rank, sink);
    MPI_Finalize();
    /* After MPI_Finalize the ranks are independent: the others exit (and their rr traces complete)
     * before rank 2 crashes, so mpirun does not kill a rank that is still being recorded. */
    if (rank == 2) {
        sleep(8);
        sink += use_table(3);
    }
    return 0;
}
