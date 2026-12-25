/* WI-083 fixture: custom pool/arena allocator attribution + anonymous mmap/munmap tracking. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static volatile void *g_keep[16];
static int g_keep_n = 0;

__attribute__((noinline)) static void *my_arena_alloc(size_t n) {
    void *p = malloc(n);
    if (p) memset(p, 0x33, n);
    return p;
}

__attribute__((noinline)) static void alloc_mesh_state(int rank) {
    size_t sz = (rank == 1) ? (6u << 20) : (64u << 10);
    g_keep[g_keep_n++] = my_arena_alloc(sz);
}

__attribute__((noinline)) static void alloc_halo_cache(int rank) {
    size_t sz = (rank == 2) ? (4u << 20) : (64u << 10);
    g_keep[g_keep_n++] = my_arena_alloc(sz);
}

__attribute__((noinline)) static void alloc_mmap_region(int rank) {
    size_t tmp_sz = 2u << 20;
    void *tmp = mmap(NULL, tmp_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (tmp != MAP_FAILED) {
        memset(tmp, 0x11, 4096);
        munmap(tmp, tmp_sz);
    }
    if (rank == 3) {
        size_t leak_sz = 8u << 20;
        void *leaked = mmap(NULL, leak_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (leaked != MAP_FAILED) {
            memset(leaked, 0x22, 4096);
            g_keep[g_keep_n++] = leaked;
        }
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    alloc_mesh_state(rank);
    alloc_halo_cache(rank);
    alloc_mmap_region(rank);

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
