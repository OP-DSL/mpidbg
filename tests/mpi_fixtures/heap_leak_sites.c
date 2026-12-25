/* MPI fixture for WI-077 (heap allocation sites) and WI-081 (--mem-threshold pre-OOM guard).
 * Rank 1 leaks memory inside `leak_grid_cells()`; other ranks allocate & free cleanly inside
 * `scratch_work()`. With `--grow`, rank 1 allocates 4 MiB chunks with touched pages until stopped.
 * With `--churn`, rank 1 holds 200,000 small blocks from one call site at once (more than the tracker's live-pointer
 * table can remember) and frees them all: nothing is leaked, and the site must not look like a leak. */
#define _DEFAULT_SOURCE
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static volatile void *g_sink = NULL;

__attribute__((noinline))
static void *leak_grid_cells(size_t bytes) {
    char *p = (char *)malloc(bytes);
    if (p) {
        /* Touch every page so VmRSS grows with physical OS allocations (WI-081). */
        for (size_t i = 0; i < bytes; i += 4096) {
            p[i] = (char)(i & 0xff);
        }
    }
    return p;
}

__attribute__((noinline))
static void *churn_cell(void) {
    return malloc(64);
}

__attribute__((noinline))
static void churn_all(void) {
    enum { N = 200000 };
    void **p = (void **)malloc((size_t)N * sizeof *p);
    if (!p) return;
    for (int i = 0; i < N; i++) p[i] = churn_cell();
    for (int i = 0; i < N; i++) free(p[i]);
    free(p);
}

__attribute__((noinline))
static void scratch_work(size_t bytes) {
    char *p = (char *)malloc(bytes);
    if (p) {
        memset(p, 1, bytes);
        g_sink = p;
        free(p);
    }
}

__attribute__((noinline))
static void checkpoint_stop(int rank) {
    (void)rank;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int grow = (argc > 1 && strcmp(argv[1], "--grow") == 0);
    int churn = (argc > 1 && strcmp(argv[1], "--churn") == 0);

    if (churn) {
        if (rank == 1) churn_all();
        MPI_Barrier(MPI_COMM_WORLD);
        checkpoint_stop(rank);
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Finalize();
        return 0;
    }

    if (grow) {
        /* Keep growing rank 1's RSS until `--mem-threshold` stops the job before OOM. */
        void *ptrs[256];
        int n = 0;
        for (int iter = 0; iter < 60; iter++) {
            scratch_work(256 * 1024);
            if (rank == 1 && n < 256) {
                ptrs[n++] = leak_grid_cells(4 * 1024 * 1024);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            usleep(60000);
        }
        g_sink = ptrs[0];
    } else {
        for (int iter = 0; iter < 8; iter++) {
            scratch_work(512 * 1024);
            if (rank == 1) {
                g_sink = leak_grid_cells(2 * 1024 * 1024);
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        checkpoint_stop(rank);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
