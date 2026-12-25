/* WI-085 fixture: tests (1) attach-time heap tracker injection (no LD_PRELOAD, pre-attach alloc
 * freed safely after attach, post-attach alloc tracked with call sites) and (2) static-link
 * archive (`libmpidbg_heap_tracker_static.a` via `-Wl,--wrap=malloc,...`). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile void *g_post_leak = NULL;

__attribute__((noinline)) static void *pre_attach_alloc(void) {
    void *p = malloc(1u << 20);
    if (p) memset(p, 0x11, 4096);
    return p;
}

__attribute__((noinline)) static void ready_for_attach(void) {
    volatile int x = 1;
    (void)x;
}

__attribute__((noinline)) static void post_attach_alloc(int rank, void *pre_buf) {
    /* Freeing a buffer allocated before attach must work cleanly. */
    free(pre_buf);

    /* Allocate a temporary buffer and free it, plus a rank-1 asymmetric leak. */
    void *tmp = malloc(512u << 10);
    if (tmp) {
        memset(tmp, 0x22, 4096);
        free(tmp);
    }
    size_t sz = (rank == 1) ? (6u << 20) : (64u << 10);
    void *buf = malloc(sz);
    if (buf) {
        memset(buf, 0x33, 4096);
        g_post_leak = buf;
    }
}

__attribute__((noinline)) static void post_attach_done(void) {
    volatile int y = 2;
    (void)y;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    void *pre = pre_attach_alloc();
    MPI_Barrier(MPI_COMM_WORLD);
    ready_for_attach();

    post_attach_alloc(rank, pre);
    MPI_Barrier(MPI_COMM_WORLD);
    post_attach_done();

    MPI_Finalize();
    return 0;
}
