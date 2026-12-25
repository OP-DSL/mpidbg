#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void divergent_boundary_loop(int rank) {
    volatile unsigned long counter = 0;
    while (1) {
        counter += (unsigned long)(rank + 1);
        usleep(10000);
    }
}

static void deadlock_ssend_ring(int rank, int size) {
    int next = (rank + 1) % size;
    int prev = (rank + size - 1) % size;
    int send_val = rank * 10;
    int recv_val = -1;
    /* Synchronous send by every rank before any matching recv -> guaranteed cycle */
    MPI_Ssend(&send_val, 1, MPI_INT, next, 77, MPI_COMM_WORLD);
    MPI_Recv(&recv_val, 1, MPI_INT, prev, 77, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

/* Ranks 0 and 1 both block receiving from each other; the rest wait in a barrier. */
static void deadlock_recv_pair(int rank) {
    int v = -1;
    if (rank < 2) {
        MPI_Recv(&v, 1, MPI_INT, 1 - rank, 5, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

/* Rank 0 eagerly sends tag 6 but rank 1 waits for tag 5 (-> unexpected message at rank 1), then
 * rank 0 waits for a reply rank 1 never sends. */
static void deadlock_tag_mismatch(int rank) {
    int v = 42, r = -1;
    if (rank == 0) {
        MPI_Send(&v, 1, MPI_INT, 1, 6, MPI_COMM_WORLD);
        MPI_Recv(&r, 1, MPI_INT, 1, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else if (rank == 1) {
        MPI_Recv(&r, 1, MPI_INT, 0, 5, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(&v, 1, MPI_INT, 0, 9, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

/* Nonblocking ring with mismatched tags: every rank waits (MPI_Waitall) on a receive from its left
 * neighbour with tag 1 while the neighbour sent tag 2. */
static void deadlock_nb_ring(int rank, int size) {
    int next = (rank + 1) % size, prev = (rank + size - 1) % size;
    int s = rank, r = -1;
    MPI_Request req[2];
    MPI_Irecv(&r, 1, MPI_INT, prev, 1, MPI_COMM_WORLD, &req[0]);
    MPI_Isend(&s, 1, MPI_INT, next, 2, MPI_COMM_WORLD, &req[1]);
    MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *mode = "p2p";
    int timeout_sec = 20; /* Safety self-destruct so unattended tests never leak Slurm nodes */
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--divergent") == 0) {
            mode = "divergent";
        } else if (strcmp(argv[i], "--pair") == 0) {
            mode = "pair";
        } else if (strcmp(argv[i], "--tag-mismatch") == 0) {
            mode = "tag";
        } else if (strcmp(argv[i], "--nb-ring") == 0) {
            mode = "nbring";
        } else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            timeout_sec = atoi(argv[++i]);
        }
    }
    if (timeout_sec > 0) {
        alarm((unsigned int)timeout_sec);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (strcmp(mode, "divergent") == 0 && size >= 2) {
        if (rank == size - 1) {
            divergent_boundary_loop(rank);
        } else {
            double local = (double)rank, sum = 0.0;
            MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
    } else if (strcmp(mode, "pair") == 0) {
        deadlock_recv_pair(rank);
    } else if (strcmp(mode, "tag") == 0) {
        deadlock_tag_mismatch(rank);
    } else if (strcmp(mode, "nbring") == 0) {
        deadlock_nb_ring(rank, size);
    } else {
        deadlock_ssend_ring(rank, size);
    }

    MPI_Finalize();
    return 0;
}
