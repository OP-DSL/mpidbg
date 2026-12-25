/* Regression fixture for Phase 8 review bugs:
 *   BUG-023: quar (2 MiB quarantine cap), persist (1 overflow + 1000 ops -> 1 report)
 *   BUG-024: envcheck (verify OMPI_MCA_memory / UCX_MEM_MMAP_HOOK_MODE not forced when TRACK_MMAP=0)
 *   BUG-025: huge (SIZE_MAX / overflow -> NULL + ENOMEM), forkfree (child free/realloc under MALLOC_CHECK_=3)
 *   BUG-026: envsupp (DOUBLE_FREE + intentional leak suppressed via MPIDBG_HEAP_SUPPRESS with colons)
 *   BUG-027: ptrinfo-ext (large BSS array, OpenMP worker stack, and rank stopped inside MPI_Barrier)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <mpi.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* 16 MiB zero-initialized static array placed in anonymous BSS extension after exe data segment. */
static double g_big_bss[2 * 1024 * 1024];
static volatile char g_sink = 0;

static void mark_ok(const char *tag, int rank) {
    const char *dir = getenv("BUGFIX_RESULT_DIR");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.rank%d", dir, tag, rank);
    FILE *f = fopen(path, "w");
    if (f) {
        fprintf(f, "ok\n");
        fclose(f);
    }
}

static long read_self_rss_kib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long rss = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            rss = atol(line + 6);
            break;
        }
    }
    fclose(f);
    return rss;
}

__attribute__((noinline))
static char *alloc_env_leaked(size_t n) {
    char *p = (char *)malloc(n);
    if (p) memset(p, 0x33, n);
    return p;
}

__attribute__((noinline))
static void release_env_df(char *p) {
    free(p);
}

__attribute__((noinline))
static void inspect_ext_ptrs(double *p_bss, int *p_omp_stack, char *p_heap) {
    (void)p_bss;
    (void)p_omp_stack;
    (void)p_heap;
    g_sink = 1;
}

__attribute__((noinline))
static void hold_in_barrier(int rank, char *p_local_buf) {
    (void)p_local_buf;
    if (rank == 1) {
        /* Rank 1 reaches a breakpoint while rank 0 is already parked inside MPI_Barrier. */
        usleep(200000);
        g_sink = p_local_buf[0];
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

__attribute__((noinline))
static void ready_for_attach_check(void) {
    g_sink = 2;
}

__attribute__((noinline))
static void post_attach_overflow(int rank) {
    char *p = (char *)malloc(64);
    if (!p) return;
    memset(p, 0x11, 64);
    if (rank == 1) {
        p[64] = 0x7f; /* 1-byte overflow caught by attach-time `--heap-check fast` */
    }
    free(p);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const char *mode = (argc > 1) ? argv[1] : "quar";

    if (strcmp(mode, "quar") == 0) {
        /* BUG-023: repeatedly alloc & free 2 MiB blocks; quarantine cap (16 MiB) must hold. */
        long peak_rss_kib = 0;
        for (int i = 0; i < 200; i++) {
            size_t sz = 2u * 1024u * 1024u;
            char *p = (char *)malloc(sz);
            if (!p) {
                fprintf(stderr, "rank %d: malloc 2MiB failed at iter %d\n", rank, i);
                MPI_Abort(MPI_COMM_WORLD, 2);
            }
            memset(p, (int)(i & 0xff), sz);
            free(p);
            if ((i % 25) == 0) {
                long r = read_self_rss_kib();
                if (r > peak_rss_kib) peak_rss_kib = r;
            }
        }
        long end_rss = read_self_rss_kib();
        if (end_rss > peak_rss_kib) peak_rss_kib = end_rss;
        /* Without the cap fix, 200 * 2 MiB = ~400+ MiB resident. Cap is 16 MiB (+ MPI baseline ~40 MiB). */
        if (peak_rss_kib > 180 * 1024) {
            fprintf(stderr, "rank %d: quarantine RSS exceeded cap: %ld KiB\n", rank, peak_rss_kib);
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        mark_ok("quar", rank);
    } else if (strcmp(mode, "persist") == 0) {
        /* BUG-023: one uncorrected 1-byte overflow followed by 1000 malloc/free pairs -> 1 report. */
        char *victim = (char *)malloc(64);
        if (!victim) MPI_Abort(MPI_COMM_WORLD, 2);
        memset(victim, 0x11, 64);
        if (rank == 0) {
            victim[64] = 0x7f; /* 1-byte overflow into rear fencepost, left uncorrected */
        }
        for (int i = 0; i < 1000; i++) {
            char *tmp = (char *)malloc(32);
            if (tmp) {
                tmp[0] = (char)i;
                free(tmp);
            }
        }
        free(victim);
        MPI_Barrier(MPI_COMM_WORLD);
        mark_ok("persist", rank);
    } else if (strcmp(mode, "huge") == 0) {
        /* BUG-025: SIZE_MAX and padded-size overflow requests must return NULL with errno == ENOMEM. */
        volatile size_t huge1 = (size_t)-1;
        volatile size_t huge2 = SIZE_MAX - 16u;
        volatile size_t half = (SIZE_MAX / 2u) + 1u;

        errno = 0;
        void *p1 = malloc(huge1);
        if (p1 != NULL || errno != ENOMEM) {
            fprintf(stderr, "rank %d: malloc(SIZE_MAX) -> %p errno=%d\n", rank, p1, errno);
            MPI_Abort(MPI_COMM_WORLD, 10);
        }
        errno = 0;
        void *p2 = malloc(huge2);
        if (p2 != NULL || errno != ENOMEM) {
            fprintf(stderr, "rank %d: malloc(SIZE_MAX-16) -> %p errno=%d\n", rank, p2, errno);
            MPI_Abort(MPI_COMM_WORLD, 11);
        }
        errno = 0;
        void *p3 = calloc(half, 4u);
        if (p3 != NULL || errno != ENOMEM) {
            fprintf(stderr, "rank %d: calloc overflow -> %p errno=%d\n", rank, p3, errno);
            MPI_Abort(MPI_COMM_WORLD, 12);
        }
        void *p4 = (void *)0xdeadbeef;
        int rc = posix_memalign(&p4, 64u, huge2);
        if (rc != ENOMEM || p4 != (void *)0xdeadbeef) {
            fprintf(stderr, "rank %d: posix_memalign overflow -> rc=%d p4=%p\n", rank, rc, p4);
            MPI_Abort(MPI_COMM_WORLD, 13);
        }
        mark_ok("huge", rank);
    } else if (strcmp(mode, "forkfree") == 0) {
        /* BUG-025: child after fork() frees and reallocs parent's fenced/guarded blocks under MALLOC_CHECK_=3. */
        char *b_free = (char *)malloc(128);
        char *b_realloc = (char *)malloc(64);
        if (!b_free || !b_realloc) MPI_Abort(MPI_COMM_WORLD, 20);
        memset(b_free, 0x55, 128);
        memcpy(b_realloc, "hello-parent-data", 18);

        pid_t pid = fork();
        if (pid < 0) MPI_Abort(MPI_COMM_WORLD, 21);
        if (pid == 0) {
            free(b_free);
            char *grown = (char *)realloc(b_realloc, 256);
            if (!grown || memcmp(grown, "hello-parent-data", 18) != 0) _exit(22);
            free(grown);
            char *fresh = (char *)malloc(96);
            if (!fresh) _exit(23);
            memset(fresh, 0x77, 96);
            free(fresh);
            _exit(0);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "rank %d: forked child failed status=0x%x\n", rank, status);
            MPI_Abort(MPI_COMM_WORLD, 24);
        }
        free(b_free);
        free(b_realloc);
        mark_ok("forkfree", rank);
    } else if (strcmp(mode, "envsupp") == 0) {
        /* BUG-026: DOUBLE_FREE + exit LEAK suppressed via MPIDBG_HEAP_SUPPRESS with `;` separator. */
        char *b = (char *)malloc(128);
        release_env_df(b);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) {
            release_env_df(b);
        }
        char *leaked = alloc_env_leaked(8192);
        if (leaked) g_sink = leaked[0];
        MPI_Barrier(MPI_COMM_WORLD);
        mark_ok("envsupp", rank);
    } else if (strcmp(mode, "envcheck") == 0) {
        /* BUG-024: verify OMPI_MCA_memory and UCX_MEM_MMAP_HOOK_MODE are NOT forced when TRACK_MMAP=0. */
        const char *ompi = getenv("OMPI_MCA_memory");
        const char *ucx = getenv("UCX_MEM_MMAP_HOOK_MODE");
        if (ompi && strcmp(ompi, "^patcher") == 0) {
            fprintf(stderr, "rank %d: unexpected OMPI_MCA_memory=%s\n", rank, ompi);
            MPI_Abort(MPI_COMM_WORLD, 30);
        }
        if (ucx && strcmp(ucx, "none") == 0) {
            fprintf(stderr, "rank %d: unexpected UCX_MEM_MMAP_HOOK_MODE=%s\n", rank, ucx);
            MPI_Abort(MPI_COMM_WORLD, 31);
        }
        mark_ok("envcheck", rank);
    } else if (strcmp(mode, "ptrinfo-ext") == 0) {
        /* BUG-027: ptrinfo on large BSS array, OpenMP worker thread stack, and inside MPI_Barrier. */
        g_big_bss[1000] = (double)rank + 1.5;
        char *p_heap = (char *)malloc(256);
        if (p_heap) p_heap[0] = (char)(rank + 1);

        #pragma omp parallel num_threads(2)
        {
            int tid = omp_get_thread_num();
            int worker_local = tid + rank + 7;
            if (tid == 1) {
                inspect_ext_ptrs(&g_big_bss[1000], &worker_local, p_heap);
            }
        }
        hold_in_barrier(rank, p_heap);
        free(p_heap);
        mark_ok("ptrinfo-ext", rank);
    } else if (strcmp(mode, "threads") == 0) {
        /* WI-106: multithreaded concurrent malloc/free churn under --heap-check balanced. */
        int failed = 0;
        #pragma omp parallel num_threads(4) reduction(|:failed)
        {
            int tid = omp_get_thread_num();
            for (int i = 0; i < 1500; i++) {
                size_t sz = (size_t)(32 + ((tid * 17 + i * 13) % 512));
                char *p = (char *)malloc(sz);
                if (!p) {
                    failed = 1;
                    continue;
                }
                p[0] = (char)tid;
                p[sz - 1] = (char)(i & 0xff);
                if ((i % 10) == 0) {
                    char *q = (char *)realloc(p, sz + 64);
                    if (q) p = q;
                }
                free(p);
            }
        }
        if (failed) MPI_Abort(MPI_COMM_WORLD, 40);
        MPI_Barrier(MPI_COMM_WORLD);
        mark_ok("threads", rank);
    } else if (strcmp(mode, "attach-check") == 0) {
        /* WI-106: wait for attach-time injection with `--heap-check fast`, then trigger overflow. */
        ready_for_attach_check();
        MPI_Barrier(MPI_COMM_WORLD);
        post_attach_overflow(rank);
        MPI_Barrier(MPI_COMM_WORLD);
        mark_ok("attach-check", rank);
    }

    MPI_Finalize();
    return 0;
}
