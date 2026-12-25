/* Fixtures for the PR 15 review fixes to the heap tracker (WI-079/WI-085 hardening).
 *
 *   many <N>            N live 32-byte blocks at once, then free them all. A correct program; more live blocks
 *                       than the tracker's live table can record must not make it crash under --heap-check.
 *   getline             a block malloc'ed by the application is grown by libc (getline -> realloc) and freed.
 *                       Under attach-time injection or the static archive libc is not rewired, so this used to
 *                       hand a fenced pointer to glibc's realloc.
 *   plant-heaperr <f>   plants a symlink where the shim writes its heap-error report, then overflows a block.
 *                       The shim must not write through the link into <f>.
 *   plant-maps <f>      plants a symlink where the shim writes its exit-time `.maps` snapshot, then leaks.
 *
 * `ready_for_attach` / `post_getline_done` are breakpoint anchors for the attach-time test. */
#define _GNU_SOURCE
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The agent digest does not carry rank stdout, so a rank that reached the end of its mode also leaves a marker
 * file `$ROBUST_RESULT_DIR/<what>.rank<r>` for the test to count. */
static void mark(const char *what, int rank) {
    printf("ROBUST %s OK rank %d\n", what, rank);
    const char *dir = getenv("ROBUST_RESULT_DIR");
    if (!dir || !*dir) return;
    char path[600];
    snprintf(path, sizeof path, "%s/%s.rank%d", dir, what, rank);
    FILE *f = fopen(path, "w");
    if (f) {
        fputs("ok\n", f);
        fclose(f);
    }
}

__attribute__((noinline)) static void ready_for_attach(void) { volatile int x = 1; (void)x; }
__attribute__((noinline)) static void post_getline_done(void) { volatile int y = 2; (void)y; }

static int mode_many(int n, int rank) {
    void **v = calloc((size_t)n, sizeof(void *));
    if (!v) return 2;
    for (int i = 0; i < n; i++) {
        v[i] = malloc(32);
        if (!v[i]) return 3;
        memset(v[i], i & 0xff, 32);
    }
    for (int i = 0; i < n; i++) {
        if (((unsigned char *)v[i])[31] != (unsigned char)(i & 0xff)) return 4;
        free(v[i]);
    }
    free(v);
    mark("many", rank);
    return 0;
}

static int mode_getline(int rank) {
    ready_for_attach();
    char *buf = malloc(16);
    size_t cap = 16;
    FILE *f = fopen("/etc/passwd", "r");
    ssize_t n = f ? getline(&buf, &cap, f) : -1; /* libc: realloc(buf, ...) */
    free(buf);
    if (f) fclose(f);
    post_getline_done();
    if (n > 0) mark("getline", rank);
    return n > 0 ? 0 : 5;
}

static int mode_plant_heaperr(const char *victim, int rank) {
    char link[128];
    snprintf(link, sizeof link, "/tmp/mpidbg-heaperr-%d.info.tmp", (int)getpid());
    unlink(link);
    if (symlink(victim, link) != 0) return 6;
    char *p = malloc(64);
    p[64] = 1; /* rear fencepost overwritten: reported when the block is freed */
    free(p);
    mark("plant-heaperr", rank);
    return 0;
}

static int mode_plant_maps(const char *victim, int rank) {
    const char *prefix = getenv("MPIDBG_HEAP_PREFIX");
    if (!prefix || !*prefix) return 7;
    char link[600];
    snprintf(link, sizeof link, "%s%d.maps", prefix, (int)getpid());
    unlink(link);
    if (symlink(victim, link) != 0) return 6;
    void *leak = malloc(1 << 20);
    memset(leak, 1, 1 << 20);
    mark("plant-maps", rank);
    return 0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const char *m = argc > 1 ? argv[1] : "";
    int rc = 64;
    if (!strcmp(m, "many")) rc = mode_many(argc > 2 ? atoi(argv[2]) : 200000, rank);
    else if (!strcmp(m, "getline")) rc = mode_getline(rank);
    else if (!strcmp(m, "plant-heaperr") && argc > 2) rc = mode_plant_heaperr(argv[2], rank);
    else if (!strcmp(m, "plant-maps") && argc > 2) rc = mode_plant_maps(argv[2], rank);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return rc;
}
