/* WI-018 fixture: single-rank heap leak (--leak-rank N) and an all-rank heap-buffer-overflow
 * (--oob, build with -fsanitize=address). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *leaked[256];

static void churn(int rank, int iter, int leak_rank) {
    char *tmp = (char *)malloc(64 * 1024);
    memset(tmp, iter & 0xff, 64 * 1024);
    free(tmp);
    if (rank == leak_rank && iter < 256) {
        leaked[iter] = malloc(8u << 20); /* 8 MiB per iteration, never freed */
        memset(leaked[iter], 1, 8u << 20);
    }
}

static int oob_write(int rank) {
    int *buf = (int *)malloc(5 * sizeof(int));
    for (int i = 0; i <= 5; ++i) { /* writes buf[5]: heap-buffer-overflow */
        buf[i] = rank + i;           /* OOB_LINE */
    }
    int r = buf[0];
    free(buf);
    return r;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int leak_rank = -1, iters = 20, oob = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--leak-rank") == 0 && i + 1 < argc) leak_rank = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--oob") == 0) oob = 1;
    }
    for (int it = 0; it < iters; ++it) churn(rank, it, leak_rank);
    int sink = 0;
    if (oob) sink = oob_write(rank);
    MPI_Barrier(MPI_COMM_WORLD); /* DONE_LINE */
    if (rank == 0) printf("memory_bugs done %d\n", sink);
    MPI_Finalize();
    return 0;
}
