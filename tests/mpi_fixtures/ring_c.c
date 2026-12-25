#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int pass_ring_token(int rank, int size, int trip, int token) {
    int next = (rank + 1) % size;
    int prev = (rank + size - 1) % size;
    if (rank == 0) {
        token += (trip + 1);
        MPI_Send(&token, 1, MPI_INT, next, 100 + trip, MPI_COMM_WORLD);
        MPI_Recv(&token, 1, MPI_INT, prev, 100 + trip, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        MPI_Recv(&token, 1, MPI_INT, prev, 100 + trip, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        token += rank;
        MPI_Send(&token, 1, MPI_INT, next, 100 + trip, MPI_COMM_WORLD);
    }
    return token;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int trips = (argc > 1) ? atoi(argv[1]) : 4;
    int token = 0;
    for (int t = 0; t < trips; ++t) {
        token = pass_ring_token(rank, size, t, token);
    }

    if (rank == 0) {
        printf("ring_c OK: size=%d trips=%d final_token=%d\n", size, trips, token);
        fflush(stdout);
    }
    MPI_Finalize();
    return 0;
}
