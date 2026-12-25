/* MPI fixture for WI-079 (--heap-check without rebuild) and WI-080 (ptrinfo).
 * Compiled with plain `mpicc -g -O0 -fno-omit-frame-pointer` (no ASan / sanitizer rebuild!). */
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double g_shared_table[64] = {1.0, 2.0, 3.0};
static volatile char g_sink = 0;

__attribute__((noinline))
static char *alloc_stencil_buf(size_t n) {
    char *p = (char *)malloc(n);
    if (p) {
        memset(p, 0x11, n);
    }
    return p;
}

__attribute__((noinline))
static void release_stencil_buf(char *p) {
    free(p);
}

__attribute__((noinline))
static char *alloc_expected_cache(size_t n) {
    char *p = (char *)malloc(n);
    if (p) {
        memset(p, 0x22, n);
    }
    return p;
}

__attribute__((noinline))
static void inspect_pointers(char *p_buf, char *p_null, int *p_stack, double *p_global, char *p_fence) {
    /* Breakpoint target for WI-080 `ptrinfo` verification across all ranks. */
    (void)p_buf;
    (void)p_null;
    (void)p_stack;
    (void)p_global;
    (void)p_fence;
    g_sink = 1;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const char *mode = (argc > 1) ? argv[1] : "--overflow";

    if (strcmp(mode, "--overflow") == 0) {
        char *buf = alloc_stencil_buf(64);
        if (rank == 1) {
            /* 4-byte fencepost overwrite past end of 64-byte buffer. */
            buf[64] = 0x7f;
            buf[65] = 0x7f;
            buf[66] = 0x7f;
            buf[67] = 0x7f;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        release_stencil_buf(buf);
    } else if (strcmp(mode, "--double-free") == 0) {
        char *buf = alloc_stencil_buf(128);
        release_stencil_buf(buf);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 2) {
            release_stencil_buf(buf);
        }
        /* Intentional small cache allocation kept alive until exit (used to verify WI-084 LEAK
         * suppression deterministically when DOUBLE_FREE is suppressed). */
        char *keep = alloc_expected_cache(4096);
        if (keep) g_sink = keep[0];
    } else if (strcmp(mode, "--uaf-write") == 0) {
        char *buf = alloc_stencil_buf(128);
        release_stencil_buf(buf);
        if (rank == 1) {
            /* Write into freed quarantined block; caught by periodic consistency check. */
            buf[16] = 0x42;
        }
        /* Trigger consistency check via a few small allocations. */
        for (int i = 0; i < 16; i++) {
            char *tmp = alloc_stencil_buf(32);
            release_stencil_buf(tmp);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    } else if (strcmp(mode, "--guard-overflow") == 0) {
        char *buf = alloc_stencil_buf(64);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 3) {
            /* 64 is 16-byte aligned, so buf[64] lands directly on the PROT_NONE trailing guard page! */
            buf[64] = 0x33;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        release_stencil_buf(buf);
    } else if (strcmp(mode, "--guard-underflow") == 0) {
        char *buf = alloc_stencil_buf(64);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 3) {
            /* buf[-1] lands directly on the PROT_NONE leading guard page! */
            buf[-1] = 0x22;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        release_stencil_buf(buf);
    } else if (strcmp(mode, "--free-protect") == 0) {
        char *buf = alloc_stencil_buf(64);
        release_stencil_buf(buf);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 2) {
            /* Read from free-protected PROT_NONE block -> instant SIGSEGV -> FREE_PROTECT_UAF. */
            g_sink = buf[8];
        }
        MPI_Barrier(MPI_COMM_WORLD);
    } else if (strcmp(mode, "--ptrinfo") == 0) {
        int local_val = rank + 10;
        char *p_buf = alloc_stencil_buf(256);
        char *p_fence = p_buf + 260; /* inside rear fencepost */
        if (rank == 3) {
            /* Rank 3 frees p_buf -> dangling pointer while ranks 0-2 remain live heap! */
            release_stencil_buf(p_buf);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        inspect_pointers(p_buf, NULL, &local_val, &g_shared_table[2], p_fence);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank != 3) {
            release_stencil_buf(p_buf);
        }
    }

    MPI_Finalize();
    return 0;
}
