/* mpidbg heap tracker & memory checker (WI-018, WI-077, WI-078, WI-079, WI-080):
 * dependency-free LD_PRELOAD allocator tracker & checker (C11, libc/libdl only).
 *
 * Publishes:
 *   1. `${MPIDBG_HEAP_PREFIX}<pid>`        Per-process counters + 4096-slot call-site table.
 *   2. `${MPIDBG_HEAP_PREFIX}<pid>.blocks` Live + recently freed block registry (alloc/free stacks,
 *                                          sizes, fencepost/guard bounds) for WI-079 guard-page
 *                                          attribution and WI-080 `ptrinfo`.
 *   3. `${MPIDBG_HEAP_PREFIX}<pid>.maps`   `/proc/self/maps` snapshot persisted on exit (WI-078).
 *   4. `/tmp/mpidbg-heaperr-<pid>.info`    Structured heap-error report written right before SIGSTOP
 *                                          when `--heap-check` detects a heap error (WI-079).
 *
 * Environment controls:
 *   MPIDBG_HEAP_PREFIX=<path-prefix>   Required to publish shared-memory tables.
 *   MPIDBG_HEAP_SITES=0|1              Enable call-site backtraces (default: 1).
 *   MPIDBG_HEAP_DEPTH=1..8             Max call-stack frames per site (default: 6).
 *   MPIDBG_HEAP_CHECK=<spec>           Heap error checking level/flags (default: off):
 *                                        fast | balanced | thorough |
 *                                        comma-separated: guard-after, guard-before, free-protect,
 *                                        interval=<N>, guard-min=<bytes>, guard-max=<count>.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <malloc.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifdef MPIDBG_STATIC_WRAP
#define HT_FN(name) __wrap_##name
extern void *__real_malloc(size_t);
extern void __real_free(void *);
extern void *__real_calloc(size_t, size_t);
extern void *__real_realloc(void *, size_t);
extern int __real_posix_memalign(void **, size_t, size_t);
extern void *__real_aligned_alloc(size_t, size_t);
extern void *__real_memalign(size_t, size_t);
extern void *__real_mmap(void *, size_t, int, int, int, off_t);
extern int __real_munmap(void *, size_t);
#else
#define HT_FN(name) name
#endif

#define MPIDBG_HEAP_MAGIC   0x4d50444248454150ULL /* "MPDBHEAP" */
#define MPIDBG_HEAP_VERSION 2ULL
#define MPIDBG_MAX_SITES    4096u
#define MPIDBG_SITE_DEPTH   8u
#define MPIDBG_LIVE_SLOTS   131072u /* power of 2 */

#define MPIDBG_BLOCKS_MAGIC 0x4d504442424c4b53ULL /* "MPDBBLKS" */
#define MPIDBG_BLOCKS_CAP   32768u
#define MPIDBG_BLOCKS_EXE   8192u /* reserved partition [0..8192) for main-executable allocations */
#define MPIDBG_BLK_PCS      6u

/* Block states in `.blocks` shm */
#define BLK_EMPTY             0u
#define BLK_LIVE              1u
#define BLK_FREED             2u
#define BLK_LIVE_GUARD_AFTER  3u
#define BLK_LIVE_GUARD_BEFORE 4u
#define BLK_FREED_PROTECTED   5u
#define BLK_GPU_LIVE          6u
#define BLK_GPU_FREED         7u

/* Heap-check flags */
#define HC_FENCEPOSTS    (1u << 0)
#define HC_BLANK_FILL    (1u << 1)
#define HC_POISON_FREE   (1u << 2)
#define HC_GUARD_AFTER   (1u << 3)
#define HC_GUARD_BEFORE  (1u << 4)
#define HC_FREE_PROTECT  (1u << 5)

#define FENCE_BYTES      16u
#define FENCE_FRONT_BYTE 0xA5u
#define FENCE_REAR_BYTE  0x5Au
#define ALLOC_FILL_BYTE  0xCCu
#define FREE_POISON_BYTE 0xDDu

#define QUARANTINE_CAP        2048u
#define QUARANTINE_MAX_BYTES  (16ULL << 20)
#define GUARD_QUARANTINE_MAX  256u

struct mpidbg_heap_site {
    uint64_t hash;       /* 0 = unused slot */
    uint64_t live_bytes;
    uint64_t cum_bytes;
    uint64_t allocs;
    uint64_t frees;
    uint32_t depth;
    uint32_t pad;
    uint64_t pcs[MPIDBG_SITE_DEPTH];
}; /* 112 B */

struct mpidbg_heap_stats {
    uint64_t magic;
    uint64_t live_bytes;
    uint64_t peak_bytes;
    uint64_t allocs;
    uint64_t frees;
    uint64_t pid;
    uint64_t version;
    uint64_t cum_alloc_bytes;
    uint64_t cum_free_bytes;
    uint64_t sites_enabled;
    uint64_t site_count;
    uint64_t site_dropped;
    struct mpidbg_heap_site sites[MPIDBG_MAX_SITES];
};

_Static_assert(sizeof(struct mpidbg_heap_site) == 112, "heap site layout");
_Static_assert(offsetof(struct mpidbg_heap_stats, sites) == 96, "heap header layout");

struct mpidbg_block_rec {
    uint64_t user_addr;
    uint64_t req_size;
    uint64_t guard_lo;
    uint64_t guard_hi;
    uint32_t state;
    uint32_t alloc_depth;
    uint32_t free_depth;
    uint32_t seq;
    uint64_t alloc_pcs[MPIDBG_BLK_PCS];
    uint64_t free_pcs[MPIDBG_BLK_PCS];
}; /* 144 B */

struct mpidbg_blocks_shm {
    uint64_t magic;
    uint64_t version;
    uint64_t cap;
    uint64_t write_seq;
    struct mpidbg_block_rec recs[MPIDBG_BLOCKS_CAP];
};

_Static_assert(sizeof(struct mpidbg_block_rec) == 144, "block rec layout");
_Static_assert(offsetof(struct mpidbg_blocks_shm, recs) == 32, "blocks shm header");

/* Allocation wrapping kinds for live_entry.wrap_kind */
#define WRAP_RAW          0u /* plain real_malloc (no fenceposts) */
#define WRAP_FENCE        1u /* real_malloc/posix_memalign with front+rear fenceposts */
#define WRAP_GUARD_AFTER  2u /* mmap with trailing PROT_NONE guard page */
#define WRAP_GUARD_BEFORE 3u /* mmap with leading PROT_NONE guard page */
#define WRAP_MMAP         4u /* user anonymous mmap() tracked via WI-083 */

/* Process-private live allocation table (allocated via mmap, never malloc). */
struct live_entry {
    uintptr_t ptr;         /* user pointer; 0 = empty, 1 = tombstone */
    uintptr_t raw_ptr;     /* underlying glibc ptr or mmap base */
    uint64_t raw_size;     /* total mmap size (for guard) or usable size (for raw) */
    uint64_t req_size;     /* user-requested byte size */
    uint64_t site_hash;
    uint32_t site_idx;
    uint32_t block_slot;   /* index into g_blocks_shm->recs (UINT32_MAX if none) */
    uint32_t wrap_kind;
    uint32_t front_pad;    /* user_ptr - raw_ptr for WRAP_FENCE */
    uint32_t alloc_depth;
    uint32_t dense_idx;    /* index in g_wrapped_live (UINT32_MAX if not wrapped) */
    uint64_t alloc_pcs[MPIDBG_BLK_PCS];
};

/* Process-private free quarantine ring (used when --heap-check is active). */
struct free_entry {
    uintptr_t user_ptr;
    uintptr_t raw_ptr;
    uint64_t raw_size;
    uint64_t req_size;
    uint32_t wrap_kind;
    uint32_t protected_flag;
    uint32_t alloc_depth;
    uint32_t free_depth;
    uint64_t alloc_pcs[MPIDBG_BLK_PCS];
    uint64_t free_pcs[MPIDBG_BLK_PCS];
};

static struct mpidbg_heap_stats fallback_stats;
static struct mpidbg_heap_stats *stats = &fallback_stats;
static struct mpidbg_blocks_shm *g_blocks_shm = NULL;
static struct live_entry *g_live_tab = NULL;
static uint32_t *g_wrapped_live = NULL;
static uint32_t g_wrapped_count = 0;
static uint32_t g_live_sweep_cursor = 0;
static uint32_t g_quar_sweep_cursor = 0;
static struct free_entry *g_quarantine = NULL;

static volatile int g_lock = 0;
static int g_sites_on = 0;
static int g_ready = 0;
static int g_is_forked_child = 0;
static uint32_t g_site_depth = 6;
static uintptr_t g_main_stack_hi = 0;
static size_t g_page_size = 4096;
static __thread int g_in_hook = 0;

/* Heap-check configuration (`WI-079`) */
static uint32_t g_hc_flags = 0;
static uint64_t g_hc_interval = 0;
static uint64_t g_hc_ops = 0;
static size_t g_guard_min_size = 16;
static uint32_t g_guard_max_live = 4096;
static uint32_t g_guard_lib_cap = 256;
static uint32_t g_guard_live_count = 0;
/* Set once the live table could not record a block and a plain, unchecked one was handed out instead. */
static int g_live_saturated = 0;
static uint32_t g_guard_lib_live = 0;
static uint32_t g_guard_quar_count = 0;
static uintptr_t g_exe_lo = 0;
static uintptr_t g_exe_hi = 0;

static int exe_range_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz; (void)data;
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type == PT_LOAD && (info->dlpi_phdr[i].p_flags & PF_X)) {
            uintptr_t s = (uintptr_t)info->dlpi_addr + (uintptr_t)info->dlpi_phdr[i].p_vaddr;
            uintptr_t e = s + (uintptr_t)info->dlpi_phdr[i].p_memsz;
            if (s < lo) lo = s;
            if (e > hi) hi = e;
        }
    }
    if (lo < hi) {
        g_exe_lo = lo;
        g_exe_hi = hi;
    }
    return 1; /* first object is always the main executable */
}

static inline int is_main_exe_pc(void *ra0) {
    uintptr_t pc = (uintptr_t)ra0;
    return g_exe_hi > g_exe_lo && pc >= g_exe_lo && pc < g_exe_hi;
}
static uint32_t g_quar_head = 0;
static uint32_t g_quar_tail = 0;
static uint32_t g_quar_count = 0;
static uint64_t g_quar_bytes = 0;
static volatile int g_err_reported = 0;

static void *(*real_malloc)(size_t);
static void (*real_free)(void *);
static void *(*real_calloc)(size_t, size_t);
static void *(*real_realloc)(void *, size_t);
static int (*real_posix_memalign)(void **, size_t, size_t);
static void *(*real_aligned_alloc)(size_t, size_t);
static void *(*real_memalign)(size_t, size_t);
static size_t (*real_malloc_usable_size)(void *);
static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static int (*real_munmap)(void *, size_t);
static void *(*real_Znwm)(size_t);
static void *(*real_Znam)(size_t);

/* WI-083: anonymous mmap tracking, C++ operator new caller forwarding, custom allocators. */
static int g_track_mmap = 1;
static __thread void *g_outer_ra = NULL;
#define MAX_CUSTOM_ALLOCS 16u
static char g_custom_allocs[MAX_CUSTOM_ALLOCS][64];
static uint32_t g_custom_alloc_count = 0;

/* WI-085: attach-time injection & saved shm prefix for destructor maps snapshot. */
static int g_attached_after_start = 0;
static char g_prefix_buf[512];

static void *internal_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (real_mmap) return real_mmap(addr, len, prot, flags, fd, off);
    return (void *)(intptr_t)syscall(SYS_mmap, addr, len, prot, flags, fd, off);
}

static int internal_munmap(void *addr, size_t len) {
    if (real_munmap) return real_munmap(addr, len);
    return (int)syscall(SYS_munmap, addr, len);
}

/* dlsym() may call calloc() before real_calloc is known: serve it from a static arena. */
static char bootstrap_arena[16384];
static size_t bootstrap_used;
static int resolving;

static int in_bootstrap(void *p) {
    return (char *)p >= bootstrap_arena && (char *)p < bootstrap_arena + sizeof(bootstrap_arena);
}

#ifndef MPIDBG_STATIC_WRAP
static void *resolve_sym(void *libc_handle, const char *name) {
    void *fn = dlsym(RTLD_NEXT, name);
    if (!fn && libc_handle) fn = dlsym(libc_handle, name);
    return fn;
}
#endif

static void resolve(void) {
    if (real_malloc || resolving) return;
    resolving = 1;
#ifdef MPIDBG_STATIC_WRAP
    real_malloc = __real_malloc;
    real_free = __real_free;
    real_calloc = __real_calloc;
    real_realloc = __real_realloc;
    real_posix_memalign = __real_posix_memalign;
    real_aligned_alloc = __real_aligned_alloc;
    real_memalign = __real_memalign;
    real_malloc_usable_size = NULL;
    real_mmap = __real_mmap;
    real_munmap = __real_munmap;
    real_Znwm = NULL;
    real_Znam = NULL;
#else
    void *libc_h = dlopen("libc.so.6", RTLD_NOLOAD | RTLD_LAZY);
    void *cxx_h = dlopen("libstdc++.so.6", RTLD_NOLOAD | RTLD_LAZY);
    real_malloc = (void *(*)(size_t))resolve_sym(libc_h, "malloc");
    real_free = (void (*)(void *))resolve_sym(libc_h, "free");
    real_calloc = (void *(*)(size_t, size_t))resolve_sym(libc_h, "calloc");
    real_realloc = (void *(*)(void *, size_t))resolve_sym(libc_h, "realloc");
    real_posix_memalign = (int (*)(void **, size_t, size_t))resolve_sym(libc_h, "posix_memalign");
    real_aligned_alloc = (void *(*)(size_t, size_t))resolve_sym(libc_h, "aligned_alloc");
    real_memalign = (void *(*)(size_t, size_t))resolve_sym(libc_h, "memalign");
    real_malloc_usable_size = (size_t (*)(void *))resolve_sym(libc_h, "malloc_usable_size");
    real_mmap = (void *(*)(void *, size_t, int, int, int, off_t))resolve_sym(libc_h, "mmap");
    real_munmap = (int (*)(void *, size_t))resolve_sym(libc_h, "munmap");
    real_Znwm = (void *(*)(size_t))resolve_sym(cxx_h, "_Znwm");
    real_Znam = (void *(*)(size_t))resolve_sym(cxx_h, "_Znam");
#endif
    resolving = 0;
}

static inline void ht_lock(void) {
    while (__atomic_test_and_set(&g_lock, __ATOMIC_ACQUIRE)) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
}

static inline void ht_unlock(void) {
    __atomic_clear(&g_lock, __ATOMIC_RELEASE);
}

static uint64_t hash_pcs(const uint64_t *pcs, uint32_t depth) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < depth; i++) {
        h ^= pcs[i];
        h *= 1099511628211ULL;
    }
    return h == 0 ? 1ULL : h;
}

static uint64_t hash_ptr(uintptr_t p) {
    uint64_t x = (uint64_t)p;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int pc_is_custom_alloc(uint64_t pc) {
#ifdef MPIDBG_STATIC_WRAP
    (void)pc;
    return 0;
#else
    if (g_custom_alloc_count == 0 || pc <= 0x1000) return 0;
    Dl_info dli;
    if (!dladdr((void *)(uintptr_t)pc, &dli) || !dli.dli_sname) return 0;
    for (uint32_t i = 0; i < g_custom_alloc_count; i++) {
        if (strcmp(dli.dli_sname, g_custom_allocs[i]) == 0 ||
            strstr(dli.dli_sname, g_custom_allocs[i]) != NULL) {
            return 1;
        }
    }
    return 0;
#endif
}

static uint32_t capture_pcs(uint64_t pcs[MPIDBG_SITE_DEPTH], uint32_t max_depth, void *ra0) {
    if (max_depth == 0) return 0;
    if (max_depth > MPIDBG_SITE_DEPTH) max_depth = MPIDBG_SITE_DEPTH;
    uint64_t raw[16];
    uint32_t raw_cap = g_custom_alloc_count > 0 ? 16u : max_depth;
    if (raw_cap > 16u) raw_cap = 16u;
    uint32_t rn = 0;
    uint64_t pc0 = (uint64_t)(uintptr_t)ra0;
    if (pc0 > 0x1000) {
        raw[rn++] = pc0;
    }
    if (rn < raw_cap && g_main_stack_hi != 0) {
        volatile uintptr_t sp_anchor = 0;
        uintptr_t sp = (uintptr_t)&sp_anchor;
        if (sp < g_main_stack_hi && (g_main_stack_hi - sp) <= (8ULL << 20)) {
            uintptr_t fp = (uintptr_t)__builtin_frame_address(0);
            for (uint32_t step = 0; step < raw_cap + 2 && rn < raw_cap; step++) {
                if (fp < sp || fp + 2 * sizeof(uintptr_t) > g_main_stack_hi ||
                    (fp & (sizeof(uintptr_t) - 1)) != 0) {
                    break;
                }
                const uintptr_t *frame = (const uintptr_t *)fp;
                uintptr_t next_fp = frame[0];
                uintptr_t ret_pc = frame[1];
                if (step > 0 && ret_pc > 0x1000 && ret_pc != pc0) {
                    raw[rn++] = (uint64_t)ret_pc;
                }
                if (next_fp <= fp || (next_fp - fp) > (1ULL << 20)) {
                    break;
                }
                fp = next_fp;
            }
        }
    }
    uint32_t skip = 0;
    if (g_custom_alloc_count > 0) {
        while (skip + 1 < rn && pc_is_custom_alloc(raw[skip])) {
            skip++;
        }
    }
    uint32_t n = 0;
    for (uint32_t i = skip; i < rn && n < max_depth; i++) {
        pcs[n++] = raw[i];
    }
    return n;
}

/* Async-safe / malloc-free hex + decimal formatters for heap error reporting. */
static char *fmt_str(char *p, char *end, const char *s) {
    while (*s && p < end) *p++ = *s++;
    return p;
}

static char *fmt_u64(char *p, char *end, uint64_t v) {
    char tmp[24];
    int n = 0;
    if (v == 0) tmp[n++] = '0';
    while (v > 0 && n < 24) {
        tmp[n++] = (char)('0' + (v % 10));
        v /= 10;
    }
    while (n > 0 && p < end) *p++ = tmp[--n];
    return p;
}

static char *fmt_hex(char *p, char *end, uint64_t v) {
    static const char H[] = "0123456789abcdef";
    p = fmt_str(p, end, "0x");
    char tmp[16];
    int n = 0;
    if (v == 0) tmp[n++] = '0';
    while (v > 0 && n < 16) {
        tmp[n++] = H[v & 0xf];
        v >>= 4;
    }
    while (n > 0 && p < end) *p++ = tmp[--n];
    return p;
}

static char *fmt_pcs_line(char *p, char *end, const char *label, const uint64_t *pcs, uint32_t depth) {
    p = fmt_str(p, end, label);
    for (uint32_t i = 0; i < depth && i < MPIDBG_SITE_DEPTH; i++) {
        if (i > 0) p = fmt_str(p, end, ",");
        p = fmt_hex(p, end, pcs[i]);
    }
    p = fmt_str(p, end, "\n");
    return p;
}

/* Create `path` as a new regular file owned by us. `/tmp` and `/dev/shm` are world-writable and the names derive
 * from the pid, so another user could plant a symlink (the shim would write through it into a file of ours) or a
 * file of their own at that name. O_EXCL|O_NOFOLLOW refuses both; a leftover from a crashed process with the same
 * pid is unlinked once (unlink never follows a symlink, and in a sticky directory it cannot remove another user's
 * file, in which case we give up and write nothing). The owner is checked on the descriptor. */
static int open_new_private_file(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0 && errno == EEXIST) {
        (void)unlink(path);
        fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    }
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid()) {
        close(fd);
        return -1;
    }
    return fd;
}

/* Writes `/tmp/mpidbg-heaperr-<pid>.info` atomically and stops the rank via SIGSTOP (`WI-079`).
 * Caller MUST NOT hold `g_lock`. */
static void report_heap_error_and_stop(
    const char *kind,
    uint64_t bad_addr,
    uint64_t block_addr,
    uint64_t block_size,
    int64_t offset,
    const uint64_t *detect_pcs, uint32_t detect_depth,
    const uint64_t *alloc_pcs, uint32_t alloc_depth,
    const uint64_t *free_pcs, uint32_t free_depth
) {
    if (__atomic_exchange_n(&g_err_reported, 1, __ATOMIC_ACQ_REL) != 0) {
        return;
    }
    pid_t pid = (pid_t)syscall(SYS_getpid);
    char tmp_path[128], final_path[128];
    char *p = tmp_path, *pend = tmp_path + sizeof(tmp_path) - 1;
    p = fmt_str(p, pend, "/tmp/mpidbg-heaperr-");
    p = fmt_u64(p, pend, (uint64_t)pid);
    p = fmt_str(p, pend, ".info.tmp");
    *p = '\0';

    p = final_path; pend = final_path + sizeof(final_path) - 1;
    p = fmt_str(p, pend, "/tmp/mpidbg-heaperr-");
    p = fmt_u64(p, pend, (uint64_t)pid);
    p = fmt_str(p, pend, ".info");
    *p = '\0';

    char body[1024];
    char *b = body, *bend = body + sizeof(body) - 1;
    b = fmt_str(b, bend, "kind=");
    b = fmt_str(b, bend, kind);
    b = fmt_str(b, bend, "\nbad_addr=");
    b = fmt_hex(b, bend, bad_addr);
    b = fmt_str(b, bend, "\nblock_addr=");
    b = fmt_hex(b, bend, block_addr);
    b = fmt_str(b, bend, "\nblock_size=");
    b = fmt_u64(b, bend, block_size);
    b = fmt_str(b, bend, "\noffset=");
    if (offset < 0) {
        b = fmt_str(b, bend, "-");
        b = fmt_u64(b, bend, (uint64_t)(-offset));
    } else {
        b = fmt_u64(b, bend, (uint64_t)offset);
    }
    b = fmt_str(b, bend, "\n");
    b = fmt_pcs_line(b, bend, "detect_pcs=", detect_pcs, detect_depth);
    b = fmt_pcs_line(b, bend, "alloc_pcs=", alloc_pcs, alloc_depth);
    b = fmt_pcs_line(b, bend, "free_pcs=", free_pcs, free_depth);
    *b = '\0';

    int fd = open_new_private_file(tmp_path);
    if (fd >= 0) {
        ssize_t _u = write(fd, body, (size_t)(b - body));
        (void)_u;
        close(fd);
        (void)rename(tmp_path, final_path);
    }
    syscall(SYS_kill, pid, SIGSTOP);
    /* If the debugger resumed us (e.g. error matched --heap-suppress, WI-084), re-arm reporting
     * so any subsequent unsuppressed heap error is still caught. */
    __atomic_store_n(&g_err_reported, 0, __ATOMIC_RELEASE);
}

/* Site table insert (caller holds g_lock). */
static int site_find_or_insert_locked(const uint64_t *pcs, uint32_t depth, uint64_t h, uint64_t sz) {
    uint32_t start = (uint32_t)(h % MPIDBG_MAX_SITES);
    int found = -1;
    for (uint32_t i = 0; i < MPIDBG_MAX_SITES; i++) {
        uint32_t idx = (start + i) % MPIDBG_MAX_SITES;
        struct mpidbg_heap_site *s = &stats->sites[idx];
        if (s->hash == 0) {
            s->hash = h;
            s->depth = depth;
            memset(s->pcs, 0, sizeof(s->pcs));
            memcpy(s->pcs, pcs, depth * sizeof(uint64_t));
            s->live_bytes = 0;
            s->cum_bytes = 0;
            s->allocs = 0;
            s->frees = 0;
            stats->site_count++;
            found = (int)idx;
            break;
        }
        if (s->hash == h && s->depth == depth && memcmp(s->pcs, pcs, depth * sizeof(uint64_t)) == 0) {
            found = (int)idx;
            break;
        }
    }
    if (found < 0) {
        int victim = -1;
        uint64_t min_live = UINT64_MAX;
        for (uint32_t i = 0; i < MPIDBG_MAX_SITES; i++) {
            uint64_t lv = stats->sites[i].live_bytes;
            if (lv < min_live) {
                min_live = lv;
                victim = (int)i;
                if (lv == 0) break;
            }
        }
        if (victim >= 0 && (min_live == 0 || sz > min_live)) {
            struct mpidbg_heap_site *s = &stats->sites[victim];
            s->hash = h;
            s->depth = depth;
            memset(s->pcs, 0, sizeof(s->pcs));
            memcpy(s->pcs, pcs, depth * sizeof(uint64_t));
            s->live_bytes = 0;
            s->cum_bytes = 0;
            s->allocs = 0;
            s->frees = 0;
            stats->site_dropped++;
            found = victim;
        } else {
            stats->site_dropped++;
            return -1;
        }
    }
    struct mpidbg_heap_site *site = &stats->sites[found];
    site->cum_bytes += sz;
    site->allocs += 1;
    return found;
}

/* Publish a live block record into `.blocks` shm (caller holds g_lock).
 * Main-executable (user) allocations use partition [0..MPIDBG_BLOCKS_EXE) and shared-library
 * allocations use [MPIDBG_BLOCKS_EXE..MPIDBG_BLOCKS_CAP) so MPI_Init noise never evicts user blocks. */
static uint32_t blocks_shm_record_alloc_locked(
    uintptr_t user_addr, uint64_t req_size,
    uint64_t guard_lo, uint64_t guard_hi, uint32_t state,
    const uint64_t *pcs, uint32_t depth, int from_exe
) {
    if (!g_blocks_shm) return UINT32_MAX;
    uint32_t seq = (uint32_t)(++g_blocks_shm->write_seq);
    uint32_t part_base = from_exe ? 0u : MPIDBG_BLOCKS_EXE;
    uint32_t part_len = from_exe ? MPIDBG_BLOCKS_EXE : (MPIDBG_BLOCKS_CAP - MPIDBG_BLOCKS_EXE);
    uint32_t slot = part_base + (seq % part_len);
    for (uint32_t probe = 0; probe < 32; probe++) {
        uint32_t cand = part_base + ((slot - part_base + probe) % part_len);
        uint32_t st = g_blocks_shm->recs[cand].state;
        if (st == BLK_EMPTY || st == BLK_FREED) {
            slot = cand;
            break;
        }
    }
    struct mpidbg_block_rec *r = &g_blocks_shm->recs[slot];
    r->user_addr = (uint64_t)user_addr;
    r->req_size = req_size;
    r->guard_lo = guard_lo;
    r->guard_hi = guard_hi;
    r->state = state;
    uint32_t d = depth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : depth;
    r->alloc_depth = d;
    r->free_depth = 0;
    r->seq = seq;
    memset(r->alloc_pcs, 0, sizeof(r->alloc_pcs));
    memset(r->free_pcs, 0, sizeof(r->free_pcs));
    if (d > 0) memcpy(r->alloc_pcs, pcs, d * sizeof(uint64_t));
    return slot;
}

/* Check front & rear fenceposts for a live wrapped entry. Returns:
 *   0 = clean, -1 = underflow (offset in *bad_off), +1 = overflow (offset in *bad_off). */
static int check_fenceposts(const struct live_entry *e, int64_t *bad_off) {
    if (e->wrap_kind == WRAP_FENCE) {
        const uint8_t *u = (const uint8_t *)e->ptr;
        uint32_t check_front = e->front_pad < FENCE_BYTES ? e->front_pad : FENCE_BYTES;
        for (uint32_t i = 1; i <= check_front; i++) {
            if (u[-(int)i] != FENCE_FRONT_BYTE) {
                *bad_off = -(int64_t)i;
                return -1;
            }
        }
        const uint8_t *rear = u + e->req_size;
        for (uint32_t i = 0; i < FENCE_BYTES; i++) {
            if (rear[i] != FENCE_REAR_BYTE) {
                *bad_off = (int64_t)(e->req_size + i);
                return 1;
            }
        }
    } else if (e->wrap_kind == WRAP_GUARD_AFTER) {
        /* Check front fencepost (up to FENCE_BYTES before user ptr) + alignment slack before guard page. */
        const uint8_t *u = (const uint8_t *)e->ptr;
        uintptr_t slack_front = e->ptr - e->raw_ptr;
        uint32_t check_front = slack_front < FENCE_BYTES ? (uint32_t)slack_front : FENCE_BYTES;
        for (uint32_t i = 1; i <= check_front; i++) {
            if (u[-(int)i] != FENCE_FRONT_BYTE) {
                *bad_off = -(int64_t)i;
                return -1;
            }
        }
        uintptr_t guard_start = e->raw_ptr + e->raw_size - g_page_size;
        uintptr_t rear_start = e->ptr + e->req_size;
        if (guard_start > rear_start) {
            size_t slack_rear = guard_start - rear_start;
            const uint8_t *rear = (const uint8_t *)rear_start;
            for (size_t i = 0; i < slack_rear; i++) {
                if (rear[i] != FENCE_REAR_BYTE) {
                    *bad_off = (int64_t)(e->req_size + i);
                    return 1;
                }
            }
        }
    } else if (e->wrap_kind == WRAP_GUARD_BEFORE) {
        const uint8_t *rear = (const uint8_t *)(e->ptr + e->req_size);
        uintptr_t end = e->raw_ptr + e->raw_size;
        size_t avail = (end > e->ptr + e->req_size) ? (end - (e->ptr + e->req_size)) : 0;
        size_t check_rear = avail < FENCE_BYTES ? avail : FENCE_BYTES;
        for (size_t i = 0; i < check_rear; i++) {
            if (rear[i] != FENCE_REAR_BYTE) {
                *bad_off = (int64_t)(e->req_size + i);
                return 1;
            }
        }
    }
    return 0;
}

/* Restore fencepost bytes after reporting a live corruption so the same uncorrected
 * overflow/underflow is reported once rather than re-firing on every subsequent sweep or free. */
static void repair_fenceposts(const struct live_entry *e) {
    if (e->wrap_kind == WRAP_FENCE) {
        uint8_t *u = (uint8_t *)e->ptr;
        uint32_t check_front = e->front_pad < FENCE_BYTES ? e->front_pad : FENCE_BYTES;
        if (check_front > 0) memset(u - check_front, FENCE_FRONT_BYTE, check_front);
        memset(u + e->req_size, FENCE_REAR_BYTE, FENCE_BYTES);
    } else if (e->wrap_kind == WRAP_GUARD_AFTER) {
        uint8_t *u = (uint8_t *)e->ptr;
        uintptr_t slack_front = e->ptr - e->raw_ptr;
        uint32_t check_front = slack_front < FENCE_BYTES ? (uint32_t)slack_front : FENCE_BYTES;
        if (check_front > 0) memset(u - check_front, FENCE_FRONT_BYTE, check_front);
        uintptr_t guard_start = e->raw_ptr + e->raw_size - g_page_size;
        uintptr_t rear_start = e->ptr + e->req_size;
        if (guard_start > rear_start) {
            memset((void *)rear_start, FENCE_REAR_BYTE, guard_start - rear_start);
        }
    } else if (e->wrap_kind == WRAP_GUARD_BEFORE) {
        uint8_t *rear = (uint8_t *)(e->ptr + e->req_size);
        uintptr_t end = e->raw_ptr + e->raw_size;
        size_t avail = (end > e->ptr + e->req_size) ? (end - (e->ptr + e->req_size)) : 0;
        size_t check_rear = avail < FENCE_BYTES ? avail : FENCE_BYTES;
        if (check_rear > 0) memset(rear, FENCE_REAR_BYTE, check_rear);
    }
}

static void repair_poison_block(const struct free_entry *fe) {
    if (fe->protected_flag || fe->req_size == 0) return;
    size_t limit = fe->req_size > 65536u ? 65536u : (size_t)fe->req_size;
    memset((void *)fe->user_ptr, FREE_POISON_BYTE, limit);
}

static void wrapped_live_remove_locked(struct live_entry *e) {
    uint32_t d = e->dense_idx;
    if (d == UINT32_MAX || !g_wrapped_live || g_wrapped_count == 0) return;
    e->dense_idx = UINT32_MAX;
    uint32_t last = --g_wrapped_count;
    if (d < last) {
        uint32_t moved_slot = g_wrapped_live[last];
        g_wrapped_live[d] = moved_slot;
        g_live_tab[moved_slot].dense_idx = d;
    }
}

/* Check poison pattern (`0xDD`) in a non-protected quarantined block. Returns 1 if corrupted. */
static int check_poison_block(const struct free_entry *fe, int64_t *bad_off) {
    if (fe->protected_flag || fe->req_size == 0) return 0;
    const uint8_t *u = (const uint8_t *)fe->user_ptr;
    size_t limit = fe->req_size > 65536u ? 65536u : (size_t)fe->req_size;
    size_t i = 0;
    const uint64_t poison64 = 0xDDDDDDDDDDDDDDDDULL;
    while (i + 8 <= limit) {
        uint64_t w;
        memcpy(&w, u + i, sizeof(w));
        if (w != poison64) {
            for (size_t j = 0; j < 8; j++) {
                if (u[i + j] != FREE_POISON_BYTE) {
                    *bad_off = (int64_t)(i + j);
                    return 1;
                }
            }
        }
        i += 8;
    }
    for (; i < limit; i++) {
        if (u[i] != FREE_POISON_BYTE) {
            *bad_off = (int64_t)i;
            return 1;
        }
    }
    return 0;
}

/* Release the underlying memory of an evicted quarantine entry (caller must NOT hold g_lock). */
static void release_free_entry_mem(const struct free_entry *fe) {
    if (fe->wrap_kind == WRAP_GUARD_AFTER || fe->wrap_kind == WRAP_GUARD_BEFORE) {
        internal_munmap((void *)fe->raw_ptr, (size_t)fe->raw_size);
    } else if (fe->raw_ptr != 0) {
        real_free((void *)fe->raw_ptr);
    }
}

/* Periodic consistency sweep of live fenceposts + quarantined poison blocks (`WI-079`).
 * Bounded O(1) work per trigger (rotating live/quarantine windows + always checking the most
 * recently freed blocks) so tight intervals (`interval=4`) never stall MPI_Init on dense allocs. */
static void run_consistency_check(void *ra0) {
    if (!g_live_tab || !g_hc_flags || g_err_reported) return;

    struct {
        int found;
        const char *kind;
        uint64_t bad_addr;
        uint64_t block_addr;
        uint64_t block_size;
        int64_t offset;
        uint32_t alloc_depth;
        uint32_t free_depth;
        uint64_t alloc_pcs[MPIDBG_BLK_PCS];
        uint64_t free_pcs[MPIDBG_BLK_PCS];
    } err;
    memset(&err, 0, sizeof(err));

    ht_lock();
    /* 1. Scan up to 256 live wrapped blocks via dense index array + rotating cursor. */
    if (g_wrapped_live && g_wrapped_count > 0) {
        uint32_t n_check = g_wrapped_count < 256u ? g_wrapped_count : 256u;
        uint32_t cur = g_live_sweep_cursor % g_wrapped_count;
        for (uint32_t k = 0; k < n_check; k++) {
            uint32_t slot = g_wrapped_live[cur];
            cur++;
            if (cur >= g_wrapped_count) cur = 0;
            const struct live_entry *e = &g_live_tab[slot];
            if (e->ptr <= 1 || e->wrap_kind == WRAP_RAW || e->wrap_kind == WRAP_MMAP) continue;
            int64_t off = 0;
            int rc = check_fenceposts(e, &off);
            if (rc != 0) {
                err.found = 1;
                err.kind = (rc < 0) ? "BUFFER_UNDERFLOW" : "BUFFER_OVERFLOW";
                err.bad_addr = (uint64_t)((int64_t)e->ptr + off);
                err.block_addr = (uint64_t)e->ptr;
                err.block_size = e->req_size;
                err.offset = off;
                err.alloc_depth = e->alloc_depth;
                memcpy(err.alloc_pcs, e->alloc_pcs, sizeof(err.alloc_pcs));
                repair_fenceposts(e);
                break;
            }
        }
        g_live_sweep_cursor = cur;
    }
    /* 2. Scan newest 64 quarantined blocks (catches immediate UAF on next sweep) plus up to 64
     *    older quarantined blocks via rotating cursor, capped at 256 KiB total per sweep. */
    if (!err.found && (g_hc_flags & HC_POISON_FREE) && g_quarantine && g_quar_count > 0) {
        uint32_t qn = g_quar_count;
        uint32_t recent = qn < 64u ? qn : 64u;
        size_t budget = 256u * 1024u;
        for (uint32_t k = 0; k < recent && budget > 0; k++) {
            uint32_t idx = (g_quar_head + QUARANTINE_CAP - 1u - k) % QUARANTINE_CAP;
            const struct free_entry *fe = &g_quarantine[idx];
            int64_t off = 0;
            if (check_poison_block(fe, &off)) {
                err.found = 1;
                err.kind = "USE_AFTER_FREE_WRITE";
                err.bad_addr = (uint64_t)(fe->user_ptr + (uint64_t)off);
                err.block_addr = (uint64_t)fe->user_ptr;
                err.block_size = fe->req_size;
                err.offset = off;
                err.alloc_depth = fe->alloc_depth;
                err.free_depth = fe->free_depth;
                memcpy(err.alloc_pcs, fe->alloc_pcs, sizeof(err.alloc_pcs));
                memcpy(err.free_pcs, fe->free_pcs, sizeof(err.free_pcs));
                repair_poison_block(fe);
                break;
            }
            size_t scanned = fe->req_size > 65536u ? 65536u : (size_t)fe->req_size;
            budget = (scanned >= budget) ? 0 : (budget - scanned);
        }
        if (!err.found && qn > recent && budget > 0) {
            uint32_t older_n = qn - recent;
            uint32_t step = older_n < 64u ? older_n : 64u;
            uint32_t cur = g_quar_sweep_cursor % older_n;
            for (uint32_t k = 0; k < step && budget > 0; k++) {
                uint32_t idx = (g_quar_tail + cur) % QUARANTINE_CAP;
                cur++;
                if (cur >= older_n) cur = 0;
                const struct free_entry *fe = &g_quarantine[idx];
                int64_t off = 0;
                if (check_poison_block(fe, &off)) {
                    err.found = 1;
                    err.kind = "USE_AFTER_FREE_WRITE";
                    err.bad_addr = (uint64_t)(fe->user_ptr + (uint64_t)off);
                    err.block_addr = (uint64_t)fe->user_ptr;
                    err.block_size = fe->req_size;
                    err.offset = off;
                    err.alloc_depth = fe->alloc_depth;
                    err.free_depth = fe->free_depth;
                    memcpy(err.alloc_pcs, fe->alloc_pcs, sizeof(err.alloc_pcs));
                    memcpy(err.free_pcs, fe->free_pcs, sizeof(err.free_pcs));
                    repair_poison_block(fe);
                    break;
                }
                size_t scanned = fe->req_size > 65536u ? 65536u : (size_t)fe->req_size;
                budget = (scanned >= budget) ? 0 : (budget - scanned);
            }
            g_quar_sweep_cursor = cur;
        }
    }
    ht_unlock();

    if (err.found) {
        uint64_t dpcs[MPIDBG_SITE_DEPTH];
        memset(dpcs, 0, sizeof(dpcs));
        uint32_t ddepth = capture_pcs(dpcs, g_site_depth, ra0);
        report_heap_error_and_stop(
            err.kind, err.bad_addr, err.block_addr, err.block_size, err.offset,
            dpcs, ddepth, err.alloc_pcs, err.alloc_depth, err.free_pcs, err.free_depth
        );
    }
}

static void atomic_sub_sat(uint64_t *dst, uint64_t sz) {
    if (sz == 0) return;
    uint64_t cur = __atomic_load_n(dst, __ATOMIC_RELAXED);
    while (cur > 0) {
        uint64_t next = (sz >= cur) ? 0 : (cur - sz);
        if (__atomic_compare_exchange_n(dst, &cur, next, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

/* Take back the global counters register_alloc() added for a block it could not record. */
static void unaccount_alloc(uint64_t account_sz) {
    atomic_sub_sat(&stats->live_bytes, account_sz);
    atomic_sub_sat(&stats->cum_alloc_bytes, account_sz);
    atomic_sub_sat(&stats->allocs, 1);
}

/* Insert a live allocation entry and update stats + site + `.blocks` shm.
 *
 * Returns 1 when the block is recorded in the live table (so a later free()/realloc() finds it) and 0
 * when it could not be: the table has no room within the probe limit, or there is no table. A caller
 * that has handed out an offset (fenced / guarded) pointer MUST NOT return it when this returns 0,
 * because free() of an unrecorded pointer is forwarded to glibc as-is, which for an interior pointer
 * is heap corruption. For those callers a 0 also takes back the counters and writes no `.blocks`
 * record. Plain (WRAP_RAW) callers ignore the result: their pointer is the real glibc pointer. */
static int register_alloc(
    void *user_p, void *raw_p, uint64_t raw_size, uint64_t req_size,
    uint32_t wrap_kind, uint32_t front_pad, uint64_t guard_lo, uint64_t guard_hi,
    void *ra0
) {
    if (!user_p || in_bootstrap(user_p)) return 0;
    uint64_t account_sz = (wrap_kind == WRAP_RAW) ? raw_size : req_size;
    uint64_t live = __atomic_add_fetch(&stats->live_bytes, account_sz, __ATOMIC_RELAXED);
    __atomic_add_fetch(&stats->cum_alloc_bytes, account_sz, __ATOMIC_RELAXED);
    __atomic_add_fetch(&stats->allocs, 1, __ATOMIC_RELAXED);
    uint64_t peak = __atomic_load_n(&stats->peak_bytes, __ATOMIC_RELAXED);
    while (live > peak &&
           !__atomic_compare_exchange_n(&stats->peak_bytes, &peak, live, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }

    if (!g_live_tab || stats == &fallback_stats) {
        if (wrap_kind != WRAP_RAW) unaccount_alloc(account_sz);
        return 0;
    }
    uint64_t pcs[MPIDBG_SITE_DEPTH];
    memset(pcs, 0, sizeof(pcs));
    uint32_t depth = (g_sites_on || g_hc_flags) ? capture_pcs(pcs, g_site_depth, ra0) : 0;
    uint64_t h = depth > 0 ? hash_pcs(pcs, depth) : 0;

    ht_lock();
    /* Find the table slot first: a block that cannot be recorded gets no site or `.blocks` entry, so a
     * record can never describe memory the caller then frees and reuses. */
    uintptr_t key = (uintptr_t)user_p;
    uint32_t mask = MPIDBG_LIVE_SLOTS - 1u;
    uint32_t slot = (uint32_t)(hash_ptr(key) & mask);
    int first_tomb = -1;
    int dst = -1;
    for (uint32_t probe = 0; probe < 128; probe++) {
        uint32_t idx = (slot + probe) & mask;
        uintptr_t cur = g_live_tab[idx].ptr;
        if (cur == 0) {
            dst = first_tomb >= 0 ? first_tomb : (int)idx;
            break;
        }
        if (cur == 1 && first_tomb < 0) {
            first_tomb = (int)idx;
        } else if (cur == key) {
            dst = (int)idx;
            break;
        }
    }
    if (dst < 0 && first_tomb >= 0) dst = first_tomb;
    if (dst < 0) {
        stats->site_dropped++;
        if (wrap_kind != WRAP_RAW) unaccount_alloc(account_sz);
        ht_unlock();
        return 0;
    }

    int sidx = -1;
    if (g_sites_on && depth > 0) {
        sidx = site_find_or_insert_locked(pcs, depth, h, account_sz);
    }
    uint32_t blk_state = BLK_LIVE;
    if (wrap_kind == WRAP_GUARD_AFTER) blk_state = BLK_LIVE_GUARD_AFTER;
    else if (wrap_kind == WRAP_GUARD_BEFORE) blk_state = BLK_LIVE_GUARD_BEFORE;
    uint32_t bslot = blocks_shm_record_alloc_locked(
        (uintptr_t)user_p, req_size, guard_lo, guard_hi, blk_state, pcs, depth, is_main_exe_pc(ra0)
    );

    {
        struct live_entry *e = &g_live_tab[dst];
        if (e->ptr == key) {
            wrapped_live_remove_locked(e);
        }
        e->ptr = key;
        e->raw_ptr = (uintptr_t)raw_p;
        e->raw_size = raw_size;
        e->req_size = req_size;
        e->site_hash = h;
        e->site_idx = sidx >= 0 ? (uint32_t)sidx : UINT32_MAX;
        e->block_slot = bslot;
        e->wrap_kind = wrap_kind;
        e->front_pad = front_pad;
        e->alloc_depth = depth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : depth;
        e->dense_idx = UINT32_MAX;
        if (g_wrapped_live && wrap_kind != WRAP_RAW && wrap_kind != WRAP_MMAP
            && g_wrapped_count < MPIDBG_LIVE_SLOTS) {
            e->dense_idx = g_wrapped_count;
            g_wrapped_live[g_wrapped_count++] = (uint32_t)dst;
        }
        memset(e->alloc_pcs, 0, sizeof(e->alloc_pcs));
        if (e->alloc_depth > 0) memcpy(e->alloc_pcs, pcs, e->alloc_depth * sizeof(uint64_t));
        /* Only count live_bytes on the site when the allocation is stored in g_live_tab so a later
         * free can always subtract it (prevents churn ratcheting up into a false leak). */
        if (sidx >= 0) stats->sites[sidx].live_bytes += account_sz;
    }
    ht_unlock();
    return 1;
}

/* Lookup a live entry (caller holds g_lock). */
static int find_live_locked(uintptr_t key) {
    if (!g_live_tab) return -1;
    uint32_t mask = MPIDBG_LIVE_SLOTS - 1u;
    uint32_t slot = (uint32_t)(hash_ptr(key) & mask);
    for (uint32_t probe = 0; probe < 128; probe++) {
        uint32_t idx = (slot + probe) & mask;
        uintptr_t cur = g_live_tab[idx].ptr;
        if (cur == 0) return -1;
        if (cur == key) return (int)idx;
    }
    return -1;
}

/* The live table could not record a fenced / guarded block (see register_alloc), so hand out an ordinary
 * glibc block instead. Such a block is never checked, but free() of it finds nothing in the table and is
 * forwarded to glibc with the very pointer glibc returned, which is exactly right. The alternative,
 * returning the fenced pointer unrecorded, crashed correct programs with more than ~115,000 live blocks. */
static void *untracked_alloc(size_t eff_req, size_t align, int zero_init) {
    if (!__atomic_exchange_n(&g_live_saturated, 1, __ATOMIC_RELAXED)) {
        static const char msg[] =
            "mpidbg heap tracker: live-allocation table is full; allocations beyond it are not heap-checked\n";
        ssize_t _u = write(2, msg, sizeof(msg) - 1);
        (void)_u;
    }
    void *p = NULL;
    if (align > 16 && real_posix_memalign) {
        if (real_posix_memalign(&p, align, eff_req) != 0) return NULL;
    } else {
        p = real_malloc(eff_req);
    }
    if (p && zero_init) memset(p, 0, eff_req);
    return p;
}

/* Core checked allocation helper (handles malloc, calloc, memalign, aligned_alloc, posix_memalign). */
static void *checked_alloc(size_t req, size_t align, int zero_init, void *ra0) {
    size_t eff_req = req == 0 ? 1 : req;
    if (align < 16) align = 16;
    /* Reject absurd alignments or requests whose padded size would wrap size_t (`BUG-025`). */
    if (align > (1u << 24)) {
        errno = ENOMEM;
        return NULL;
    }
    size_t front_pad_sz = align > FENCE_BYTES ? align : FENCE_BYTES;
    if (eff_req > SIZE_MAX - front_pad_sz - FENCE_BYTES) {
        errno = ENOMEM;
        return NULL;
    }

    /* Guard-page path (`thorough` / `guard-after` / `guard-before`).
     * Cap library/runtime (e.g. MPI_Init) guard pages at `g_guard_lib_cap` so user application
     * allocations always have plenty of guard-page budget within Linux's `vm.max_map_count`. */
    int from_exe = is_main_exe_pc(ra0);
    int under_budget = from_exe
        ? (__atomic_load_n(&g_guard_live_count, __ATOMIC_RELAXED) < g_guard_max_live)
        : (__atomic_load_n(&g_guard_lib_live, __ATOMIC_RELAXED) < g_guard_lib_cap
           && __atomic_load_n(&g_guard_live_count, __ATOMIC_RELAXED) < g_guard_max_live);
    int want_guard = ((g_hc_flags & (HC_GUARD_AFTER | HC_GUARD_BEFORE)) != 0)
                     && eff_req >= g_guard_min_size
                     && align <= g_page_size
                     && eff_req <= SIZE_MAX - 2u * g_page_size
                     && under_budget;
    if (want_guard) {
        size_t pg = g_page_size;
        size_t data_pages = (eff_req + pg - 1u) / pg;
        if (data_pages == 0) data_pages = 1;
        size_t total = (data_pages + 1u) * pg;
        void *base = internal_mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base != MAP_FAILED) {
            __atomic_add_fetch(&g_guard_live_count, 1, __ATOMIC_RELAXED);
            if (!from_exe) __atomic_add_fetch(&g_guard_lib_live, 1, __ATOMIC_RELAXED);
            uintptr_t b = (uintptr_t)base;
            uintptr_t u = 0;
            uint64_t guard_lo = 0, guard_hi = 0;
            uint32_t wkind = WRAP_GUARD_AFTER;
                if (g_hc_flags & HC_GUARD_BEFORE) {
                wkind = WRAP_GUARD_BEFORE;
                mprotect((void *)b, pg, PROT_NONE);
                u = b + pg;
                guard_lo = (uint64_t)b;
                guard_hi = (uint64_t)(u + req + FENCE_BYTES);
                size_t rear_avail = (b + total > u + req) ? (b + total - (u + req)) : 0;
                if (rear_avail > FENCE_BYTES) rear_avail = FENCE_BYTES;
                if (rear_avail > 0) memset((void *)(u + req), FENCE_REAR_BYTE, rear_avail);
            } else {
                wkind = WRAP_GUARD_AFTER;
                uintptr_t gpage = b + data_pages * pg;
                mprotect((void *)gpage, pg, PROT_NONE);
                u = (gpage - eff_req) & ~(uintptr_t)(align - 1u);
                if (u < b) u = b;
                guard_lo = (uint64_t)(u > b + FENCE_BYTES ? u - FENCE_BYTES : b);
                guard_hi = (uint64_t)(gpage + pg);
                size_t front_avail = u - b;
                if (front_avail > FENCE_BYTES) front_avail = FENCE_BYTES;
                if (front_avail > 0) memset((void *)(u - front_avail), FENCE_FRONT_BYTE, front_avail);
                if (gpage > u + req) {
                    memset((void *)(u + req), FENCE_REAR_BYTE, gpage - (u + req));
                }
            }
            if (!zero_init && (g_hc_flags & HC_BLANK_FILL) && req > 0) {
                memset((void *)u, ALLOC_FILL_BYTE, req);
            }
            if (!register_alloc((void *)u, base, (uint64_t)total, (uint64_t)req, wkind, 0, guard_lo, guard_hi, ra0)) {
                internal_munmap(base, total);
                __atomic_sub_fetch(&g_guard_live_count, 1, __ATOMIC_RELAXED);
                if (!from_exe) __atomic_sub_fetch(&g_guard_lib_live, 1, __ATOMIC_RELAXED);
                return untracked_alloc(eff_req, align, zero_init);
            }
            if (g_hc_interval > 0 && (__atomic_add_fetch(&g_hc_ops, 1, __ATOMIC_RELAXED) % g_hc_interval) == 0) {
                run_consistency_check(ra0);
            }
            return (void *)u;
        }
    }

    /* Fencepost path (`fast` / `balanced` / guard fallback) */
    uint32_t front_pad = (uint32_t)front_pad_sz;
    size_t total = front_pad_sz + eff_req + FENCE_BYTES;
    void *raw = NULL;
    if (align > 16 && real_posix_memalign) {
        int rc = real_posix_memalign(&raw, align, total);
        if (rc != 0) {
            errno = rc;
            return NULL;
        }
    } else {
        raw = real_malloc(total);
        if (!raw) {
            errno = ENOMEM;
            return NULL;
        }
    }
    uint8_t *r = (uint8_t *)raw;
    memset(r + front_pad - FENCE_BYTES, FENCE_FRONT_BYTE, FENCE_BYTES);
    uint8_t *u = r + front_pad;
    if (zero_init && req > 0) {
        memset(u, 0, req);
    } else if ((g_hc_flags & HC_BLANK_FILL) && req > 0) {
        memset(u, ALLOC_FILL_BYTE, req);
    }
    memset(u + req, FENCE_REAR_BYTE, FENCE_BYTES);
    uint64_t guard_lo = (uint64_t)(uintptr_t)(u - FENCE_BYTES);
    uint64_t guard_hi = (uint64_t)(uintptr_t)(u + req + FENCE_BYTES);
    if (!register_alloc(u, raw, (uint64_t)total, (uint64_t)req, WRAP_FENCE, front_pad, guard_lo, guard_hi, ra0)) {
        real_free(raw);
        return untracked_alloc(eff_req, align, zero_init);
    }
    if (g_hc_interval > 0 && (__atomic_add_fetch(&g_hc_ops, 1, __ATOMIC_RELAXED) % g_hc_interval) == 0) {
        run_consistency_check(ra0);
    }
    return u;
}

/* Free handler when `--heap-check` is active (detects invalid free, double free, overflow/underflow,
 * poisons and quarantines freed blocks, and handles free-protect `mprotect(PROT_NONE)`). */
static void checked_free(void *p, void *ra0) {
    if (!p || in_bootstrap(p)) return;
    uintptr_t key = (uintptr_t)p;

    uint64_t dpcs[MPIDBG_SITE_DEPTH];
    memset(dpcs, 0, sizeof(dpcs));
    uint32_t ddepth = capture_pcs(dpcs, g_site_depth, ra0);

    int found_err = 0;
    const char *err_kind = NULL;
    uint64_t err_bad = (uint64_t)key, err_blk = 0, err_sz = 0;
    int64_t err_off = 0;
    uint32_t err_adepth = 0, err_fdepth = 0;
    uint64_t err_apcs[MPIDBG_BLK_PCS] = {0}, err_fpcs[MPIDBG_BLK_PCS] = {0};

    struct free_entry evicted[16];
    int n_evicted = 0;
    void *direct_free_raw = NULL;
    size_t direct_munmap_sz = 0;
    int forward_untracked = 0;

    ht_lock();
    int lidx = find_live_locked(key);
    if (lidx >= 0) {
        struct live_entry le = g_live_tab[lidx];
        wrapped_live_remove_locked(&g_live_tab[lidx]);
        g_live_tab[lidx].ptr = 1; /* tombstone */

        uint64_t account_sz = (le.wrap_kind == WRAP_RAW) ? le.raw_size : le.req_size;
        __atomic_sub_fetch(&stats->live_bytes, account_sz, __ATOMIC_RELAXED);
        __atomic_add_fetch(&stats->cum_free_bytes, account_sz, __ATOMIC_RELAXED);
        __atomic_add_fetch(&stats->frees, 1, __ATOMIC_RELAXED);
        if (le.site_idx < MPIDBG_MAX_SITES && stats->sites[le.site_idx].hash == le.site_hash) {
            struct mpidbg_heap_site *site = &stats->sites[le.site_idx];
            site->live_bytes = (site->live_bytes >= account_sz) ? (site->live_bytes - account_sz) : 0;
            site->frees += 1;
        }

        /* 1. Verify fenceposts before freeing */
        if (le.wrap_kind != WRAP_RAW) {
            int64_t boff = 0;
            int rc = check_fenceposts(&le, &boff);
            if (rc != 0) {
                found_err = 1;
                err_kind = (rc < 0) ? "BUFFER_UNDERFLOW" : "BUFFER_OVERFLOW";
                err_bad = (uint64_t)((int64_t)le.ptr + boff);
                err_blk = (uint64_t)le.ptr;
                err_sz = le.req_size;
                err_off = boff;
                err_adepth = le.alloc_depth;
                memcpy(err_apcs, le.alloc_pcs, sizeof(err_apcs));
            }
        }

        /* 2. Update `.blocks` shm record to FREED / FREED_PROTECTED with free stack */
        int protect_now = ((g_hc_flags & HC_FREE_PROTECT) != 0)
                          && (le.wrap_kind == WRAP_GUARD_AFTER || le.wrap_kind == WRAP_GUARD_BEFORE)
                          && g_guard_quar_count < GUARD_QUARANTINE_MAX;
        if (g_blocks_shm && le.block_slot < MPIDBG_BLOCKS_CAP
            && g_blocks_shm->recs[le.block_slot].user_addr == (uint64_t)le.ptr) {
            struct mpidbg_block_rec *br = &g_blocks_shm->recs[le.block_slot];
            br->state = protect_now ? BLK_FREED_PROTECTED : BLK_FREED;
            br->free_depth = ddepth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : ddepth;
            memset(br->free_pcs, 0, sizeof(br->free_pcs));
            if (br->free_depth > 0) memcpy(br->free_pcs, dpcs, br->free_depth * sizeof(uint64_t));
        }

        if (le.wrap_kind == WRAP_GUARD_AFTER || le.wrap_kind == WRAP_GUARD_BEFORE) {
            if (g_guard_live_count > 0) __atomic_sub_fetch(&g_guard_live_count, 1, __ATOMIC_RELAXED);
        }

        /* 3. Poison and quarantine (if enabled and not huge), else release directly */
        if (g_quarantine && le.wrap_kind != WRAP_RAW && le.req_size <= (2ULL << 20)) {
            if (protect_now) {
                size_t pg = g_page_size;
                if (le.wrap_kind == WRAP_GUARD_AFTER) {
                    mprotect((void *)le.raw_ptr, (size_t)le.raw_size - pg, PROT_NONE);
                } else {
                    mprotect((void *)(le.raw_ptr + pg), (size_t)le.raw_size - pg, PROT_NONE);
                }
                g_guard_quar_count++;
            } else if ((g_hc_flags & HC_POISON_FREE) && le.req_size > 0) {
                memset((void *)le.ptr, FREE_POISON_BYTE, (size_t)le.req_size);
            }

            /* Evict oldest entries in batches (releasing memory outside g_lock) until quarantine
             * strictly fits within QUARANTINE_CAP and QUARANTINE_MAX_BYTES (`BUG-023`). */
            uint64_t new_qbytes = le.raw_size > le.req_size ? le.raw_size : le.req_size;
            while (g_quar_count > 0
                   && (g_quar_count >= QUARANTINE_CAP || g_quar_bytes + new_qbytes > QUARANTINE_MAX_BYTES)) {
                while (g_quar_count > 0
                       && (g_quar_count >= QUARANTINE_CAP || g_quar_bytes + new_qbytes > QUARANTINE_MAX_BYTES)
                       && n_evicted < (int)(sizeof(evicted) / sizeof(evicted[0]))) {
                    struct free_entry *old = &g_quarantine[g_quar_tail];
                    if (!found_err && (g_hc_flags & HC_POISON_FREE)) {
                        int64_t uoff = 0;
                        if (check_poison_block(old, &uoff)) {
                            found_err = 1;
                            err_kind = "USE_AFTER_FREE_WRITE";
                            err_bad = (uint64_t)(old->user_ptr + (uint64_t)uoff);
                            err_blk = (uint64_t)old->user_ptr;
                            err_sz = old->req_size;
                            err_off = uoff;
                            err_adepth = old->alloc_depth;
                            err_fdepth = old->free_depth;
                            memcpy(err_apcs, old->alloc_pcs, sizeof(err_apcs));
                            memcpy(err_fpcs, old->free_pcs, sizeof(err_fpcs));
                        }
                    }
                    if (old->protected_flag && g_guard_quar_count > 0) g_guard_quar_count--;
                    uint64_t old_qbytes = old->raw_size > old->req_size ? old->raw_size : old->req_size;
                    g_quar_bytes = (g_quar_bytes >= old_qbytes) ? (g_quar_bytes - old_qbytes) : 0;
                    evicted[n_evicted++] = *old;
                    g_quar_tail = (g_quar_tail + 1u) % QUARANTINE_CAP;
                    g_quar_count--;
                }
                if (n_evicted == 0) break;
                if (g_quar_count >= QUARANTINE_CAP || g_quar_bytes + new_qbytes > QUARANTINE_MAX_BYTES) {
                    /* Release this batch outside the lock and continue draining. */
                    int batch_n = n_evicted;
                    n_evicted = 0;
                    ht_unlock();
                    for (int ei = 0; ei < batch_n; ei++) {
                        release_free_entry_mem(&evicted[ei]);
                    }
                    ht_lock();
                }
            }

            if (g_quar_count < QUARANTINE_CAP && g_quar_bytes + new_qbytes <= QUARANTINE_MAX_BYTES) {
                struct free_entry *fe = &g_quarantine[g_quar_head];
                fe->user_ptr = le.ptr;
                fe->raw_ptr = le.raw_ptr;
                fe->raw_size = le.raw_size;
                fe->req_size = le.req_size;
                fe->wrap_kind = le.wrap_kind;
                fe->protected_flag = (uint32_t)protect_now;
                fe->alloc_depth = le.alloc_depth;
                fe->free_depth = ddepth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : ddepth;
                memcpy(fe->alloc_pcs, le.alloc_pcs, sizeof(fe->alloc_pcs));
                memset(fe->free_pcs, 0, sizeof(fe->free_pcs));
                if (fe->free_depth > 0) memcpy(fe->free_pcs, dpcs, fe->free_depth * sizeof(uint64_t));
                g_quar_head = (g_quar_head + 1u) % QUARANTINE_CAP;
                g_quar_count++;
                g_quar_bytes += new_qbytes;
            } else {
                if (le.wrap_kind == WRAP_GUARD_AFTER || le.wrap_kind == WRAP_GUARD_BEFORE) {
                    direct_free_raw = (void *)le.raw_ptr;
                    direct_munmap_sz = (size_t)le.raw_size;
                } else {
                    direct_free_raw = (void *)le.raw_ptr;
                }
            }
        } else {
            if (le.wrap_kind == WRAP_GUARD_AFTER || le.wrap_kind == WRAP_GUARD_BEFORE) {
                direct_free_raw = (void *)le.raw_ptr;
                direct_munmap_sz = (size_t)le.raw_size;
            } else {
                direct_free_raw = (void *)le.raw_ptr;
            }
        }
    } else {
        /* Not in live table! Check for DOUBLE_FREE in quarantine, interior pointer, or clearly
         * invalid (stack / global / bogus) pointer. */
        int matched = 0;
        if (g_quarantine && g_quar_count > 0) {
            for (uint32_t k = 0; k < g_quar_count; k++) {
                uint32_t idx = (g_quar_head + QUARANTINE_CAP - 1u - k) % QUARANTINE_CAP;
                const struct free_entry *fe = &g_quarantine[idx];
                if (key >= fe->user_ptr && key < fe->user_ptr + fe->req_size) {
                    found_err = 1;
                    err_kind = "DOUBLE_FREE";
                    err_bad = (uint64_t)key;
                    err_blk = (uint64_t)fe->user_ptr;
                    err_sz = fe->req_size;
                    err_off = (int64_t)(key - fe->user_ptr);
                    err_adepth = fe->alloc_depth;
                    err_fdepth = fe->free_depth;
                    memcpy(err_apcs, fe->alloc_pcs, sizeof(err_apcs));
                    memcpy(err_fpcs, fe->free_pcs, sizeof(err_fpcs));
                    matched = 1;
                    break;
                }
            }
        }
        /* Once the live table has overflowed, blocks the checker could not record were handed out as plain glibc
         * blocks, so a pointer found in neither the table nor the quarantine is most likely one of those. The
         * `.blocks` heuristics below cannot tell it from an invalid or double free (a stale record can cover the
         * address of a block glibc has since reused), so forward it: checking is partial beyond the table limit. */
        if (!matched && __atomic_load_n(&g_live_saturated, __ATOMIC_RELAXED)) {
            matched = 1;
            forward_untracked = 1;
        }
        /* Check if `key` is an interior pointer into a live block or its fencepost! */
        if (!matched && g_blocks_shm) {
            for (uint32_t i = 0; i < MPIDBG_BLOCKS_CAP; i++) {
                const struct mpidbg_block_rec *br = &g_blocks_shm->recs[i];
                if (br->state == BLK_EMPTY) continue;
                if (br->state == BLK_FREED || br->state == BLK_FREED_PROTECTED) {
                    if ((uint64_t)key >= br->user_addr && (uint64_t)key < br->user_addr + br->req_size) {
                        found_err = 1;
                        err_kind = "DOUBLE_FREE";
                        err_bad = (uint64_t)key;
                        err_blk = br->user_addr;
                        err_sz = br->req_size;
                        err_off = (int64_t)((uint64_t)key - br->user_addr);
                        err_adepth = br->alloc_depth;
                        err_fdepth = br->free_depth;
                        memcpy(err_apcs, br->alloc_pcs, sizeof(err_apcs));
                        memcpy(err_fpcs, br->free_pcs, sizeof(err_fpcs));
                        matched = 1;
                        break;
                    }
                } else if ((uint64_t)key > br->user_addr && (uint64_t)key < br->user_addr + br->req_size) {
                    found_err = 1;
                    err_kind = "INVALID_FREE";
                    err_bad = (uint64_t)key;
                    err_blk = br->user_addr;
                    err_sz = br->req_size;
                    err_off = (int64_t)((uint64_t)key - br->user_addr);
                    err_adepth = br->alloc_depth;
                    memcpy(err_apcs, br->alloc_pcs, sizeof(err_apcs));
                    matched = 1;
                    break;
                }
            }
        }
        if (!matched) {
            if (g_attached_after_start) {
                /* Pointer allocated before attach: free safely without false INVALID_FREE. */
                forward_untracked = 1;
            } else {
                volatile uintptr_t sp_anchor = 0;
                uintptr_t sp = (uintptr_t)&sp_anchor;
                int on_stack = (g_main_stack_hi > 0 && key >= (sp > 65536u ? sp - 65536u : 0) && key <= g_main_stack_hi);
                int bad_align_or_low = (key < 0x10000u) || ((key & 7u) != 0);
                int in_static_obj = 0;
#ifndef MPIDBG_STATIC_WRAP
                Dl_info di;
                in_static_obj = (!on_stack && !bad_align_or_low && dladdr(p, &di) != 0);
#endif
                if (on_stack || bad_align_or_low || in_static_obj) {
                    found_err = 1;
                    err_kind = "INVALID_FREE";
                    err_bad = (uint64_t)key;
                    err_blk = 0;
                    err_sz = 0;
                    err_off = 0;
                } else {
                    /* Legitimate glibc internal __libc_malloc pointer (e.g. getcwd/asprintf). */
                    forward_untracked = 1;
                }
            }
        }
    }
    ht_unlock();

    if (found_err) {
        report_heap_error_and_stop(
            err_kind, err_bad, err_blk, err_sz, err_off,
            dpcs, ddepth, err_apcs, err_adepth, err_fpcs, err_fdepth
        );
        return; /* Do not corrupt glibc allocator after catching invalid/double free! */
    }
    for (int i = 0; i < n_evicted; i++) {
        release_free_entry_mem(&evicted[i]);
    }
    if (direct_munmap_sz > 0 && direct_free_raw) {
        internal_munmap(direct_free_raw, direct_munmap_sz);
    } else if (direct_free_raw) {
        real_free(direct_free_raw);
    } else if (forward_untracked) {
        real_free(p);
    }
    if (g_hc_interval > 0 && (__atomic_add_fetch(&g_hc_ops, 1, __ATOMIC_RELAXED) % g_hc_interval) == 0) {
        run_consistency_check(ra0);
    }
}

/* Lightweight tracking-only free path (`--heap` without `--heap-check`). */
static void account_free_plain(void *p, void *ra0) {
    if (!p || in_bootstrap(p)) return;
    if (!g_live_tab || stats == &fallback_stats) {
        if (g_attached_after_start) return;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(p) : 0;
        atomic_sub_sat(&stats->live_bytes, (uint64_t)sz);
        __atomic_add_fetch(&stats->cum_free_bytes, (uint64_t)sz, __ATOMIC_RELAXED);
        __atomic_add_fetch(&stats->frees, 1, __ATOMIC_RELAXED);
        return;
    }

    uint64_t fpcs[MPIDBG_SITE_DEPTH];
    memset(fpcs, 0, sizeof(fpcs));
    uint32_t fdepth = g_blocks_shm ? capture_pcs(fpcs, MPIDBG_BLK_PCS, ra0) : 0;

    int found = 0;
    uint64_t tracked_sz = 0;
    ht_lock();
    int lidx = find_live_locked((uintptr_t)p);
    if (lidx >= 0 && g_live_tab[lidx].wrap_kind != WRAP_MMAP) {
        struct live_entry le = g_live_tab[lidx];
        wrapped_live_remove_locked(&g_live_tab[lidx]);
        g_live_tab[lidx].ptr = 1;
        found = 1;
        tracked_sz = (le.wrap_kind == WRAP_RAW) ? le.raw_size : le.req_size;
        if (le.site_idx < MPIDBG_MAX_SITES && stats->sites[le.site_idx].hash == le.site_hash) {
            struct mpidbg_heap_site *site = &stats->sites[le.site_idx];
            site->live_bytes = (site->live_bytes >= tracked_sz) ? (site->live_bytes - tracked_sz) : 0;
            site->frees += 1;
        }
        if (g_blocks_shm && le.block_slot < MPIDBG_BLOCKS_CAP
            && g_blocks_shm->recs[le.block_slot].user_addr == (uint64_t)le.ptr) {
            struct mpidbg_block_rec *br = &g_blocks_shm->recs[le.block_slot];
            br->state = BLK_FREED;
            br->free_depth = fdepth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : fdepth;
            memset(br->free_pcs, 0, sizeof(br->free_pcs));
            if (br->free_depth > 0) memcpy(br->free_pcs, fpcs, br->free_depth * sizeof(uint64_t));
        }
    }
    ht_unlock();

    if (!found && g_attached_after_start) {
        /* Allocation predated attach: do not skew post-attach counters. */
        return;
    }
    uint64_t sz = found ? tracked_sz : (uint64_t)(real_malloc_usable_size ? real_malloc_usable_size(p) : 0);
    atomic_sub_sat(&stats->live_bytes, sz);
    __atomic_add_fetch(&stats->cum_free_bytes, sz, __ATOMIC_RELAXED);
    __atomic_add_fetch(&stats->frees, 1, __ATOMIC_RELAXED);
}

static void parse_heap_check_env(const char *spec) {
    if (!spec || !*spec) return;
    char buf[256];
    strncpy(buf, spec, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",; ", &save); tok; tok = strtok_r(NULL, ",; ", &save)) {
        if (strcmp(tok, "off") == 0 || strcmp(tok, "none") == 0) {
            g_hc_flags = 0;
            g_hc_interval = 0;
        } else if (strcmp(tok, "fast") == 0 || strcmp(tok, "low") == 0) {
            g_hc_flags |= HC_FENCEPOSTS;
        } else if (strcmp(tok, "balanced") == 0 || strcmp(tok, "medium") == 0) {
            g_hc_flags |= HC_FENCEPOSTS | HC_BLANK_FILL | HC_POISON_FREE;
            if (g_hc_interval == 0) g_hc_interval = 256;
        } else if (strcmp(tok, "thorough") == 0 || strcmp(tok, "high") == 0) {
            g_hc_flags |= HC_FENCEPOSTS | HC_BLANK_FILL | HC_POISON_FREE | HC_GUARD_AFTER | HC_FREE_PROTECT;
            if (g_hc_interval == 0) g_hc_interval = 64;
        } else if (strcmp(tok, "guard-after") == 0 || strcmp(tok, "guard") == 0) {
            g_hc_flags |= HC_FENCEPOSTS | HC_GUARD_AFTER;
            g_hc_flags &= ~HC_GUARD_BEFORE;
        } else if (strcmp(tok, "guard-before") == 0) {
            g_hc_flags |= HC_FENCEPOSTS | HC_GUARD_BEFORE;
            g_hc_flags &= ~HC_GUARD_AFTER;
        } else if (strcmp(tok, "free-protect") == 0) {
            g_hc_flags |= HC_FENCEPOSTS | HC_FREE_PROTECT;
            if (!(g_hc_flags & (HC_GUARD_AFTER | HC_GUARD_BEFORE))) g_hc_flags |= HC_GUARD_AFTER;
        } else if (strncmp(tok, "interval=", 9) == 0) {
            long iv = atol(tok + 9);
            if (iv >= 0) g_hc_interval = (uint64_t)iv;
        } else if (strncmp(tok, "guard-min=", 10) == 0) {
            long gm = atol(tok + 10);
            if (gm >= 1) g_guard_min_size = (size_t)gm;
        } else if (strncmp(tok, "guard-max=", 10) == 0) {
            long gx = atol(tok + 10);
            if (gx >= 16 && gx <= 16384) g_guard_max_live = (uint32_t)gx;
        }
    }
}

/* Lock across fork() so the child inherits a consistent copy-on-write snapshot of g_live_tab
 * (MAP_PRIVATE | MAP_ANONYMOUS). In the child, drop shared-memory stats and checking so the child
 * never corrupts the parent's counters, while keeping g_live_tab intact so free()/realloc() on
 * parent-allocated fenced or guarded blocks can unwrap them back to their true raw_ptr (`BUG-025`). */
static void heap_tracker_atfork_prepare(void) {
    ht_lock();
}

static void heap_tracker_atfork_parent(void) {
    ht_unlock();
}

static void heap_tracker_atfork_child(void) {
    __atomic_clear(&g_lock, __ATOMIC_RELEASE);
    g_sites_on = 0;
    g_hc_flags = 0;
    g_blocks_shm = NULL;
    g_wrapped_live = NULL;
    g_wrapped_count = 0;
    g_quarantine = NULL;
    g_quar_count = 0;
    g_quar_bytes = 0;
    g_ready = 0;
    g_is_forked_child = 1;
    stats = &fallback_stats;
}

static void parse_custom_alloc_env(const char *env) {
    if (!env || !*env) return;
    char buf[512];
    strncpy(buf, env, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char *saveptr = NULL;
    for (char *tok = strtok_r(buf, ",;", &saveptr); tok; tok = strtok_r(NULL, ",;", &saveptr)) {
        while (*tok == ' ' || *tok == '\t') tok++;
        size_t len = strlen(tok);
        while (len > 0 && (tok[len - 1] == ' ' || tok[len - 1] == '\t')) tok[--len] = '\0';
        if (len == 0 || g_custom_alloc_count >= MAX_CUSTOM_ALLOCS) continue;
        strncpy(g_custom_allocs[g_custom_alloc_count], tok, sizeof(g_custom_allocs[0]) - 1);
        g_custom_allocs[g_custom_alloc_count][sizeof(g_custom_allocs[0]) - 1] = '\0';
        g_custom_alloc_count++;
    }
}

static int open_own_shm_file(const char *path, size_t size) {
    /* /dev/shm is world-writable: do not follow a symlink, and do not trust a file someone else pre-created. */
    int fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid()) {
        close(fd);
        return -1;
    }
    if (ftruncate(fd, (off_t)size) != 0) {
        close(fd);
        return -1;
    }
    /* Reserve the pages now: on a full tmpfs touching them later would cause SIGBUS in the app. */
    if (posix_fallocate(fd, 0, (off_t)size) != 0) {
        close(fd);
        unlink(path);
        return -1;
    }
    return fd;
}

static int init_shm_tables(const char *prefix, const char *check_spec, int attached_after_start) {
    if (!prefix || !*prefix) return -1;
    strncpy(g_prefix_buf, prefix, sizeof(g_prefix_buf) - 1);
    g_prefix_buf[sizeof(g_prefix_buf) - 1] = '\0';
    g_attached_after_start = attached_after_start ? 1 : 0;

    const char *sites_env = getenv("MPIDBG_HEAP_SITES");
    int want_sites = (!sites_env || strcmp(sites_env, "0") != 0) ? 1 : 0;
    const char *mmap_env = getenv("MPIDBG_HEAP_TRACK_MMAP");
    if (mmap_env && (strcmp(mmap_env, "0") == 0 || strcasecmp(mmap_env, "false") == 0)) {
        g_track_mmap = 0;
    }
    parse_custom_alloc_env(getenv("MPIDBG_HEAP_CUSTOM_ALLOC"));
    if (g_custom_alloc_count > 0) {
        g_site_depth = MPIDBG_SITE_DEPTH;
    }
    const char *depth_env = getenv("MPIDBG_HEAP_DEPTH");
    if (depth_env && *depth_env) {
        long d = atol(depth_env);
        if (d >= 1 && d <= (long)MPIDBG_SITE_DEPTH) g_site_depth = (uint32_t)d;
    }
    parse_heap_check_env(check_spec);
    if (g_hc_flags != 0) want_sites = 1;

    char path[512];
    snprintf(path, sizeof(path), "%s%d", prefix, (int)getpid());
    int fd = open_own_shm_file(path, sizeof(struct mpidbg_heap_stats));
    if (fd < 0) return -2;
    void *m = internal_mmap(NULL, sizeof(struct mpidbg_heap_stats), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -4;
    struct mpidbg_heap_stats *s = (struct mpidbg_heap_stats *)m;
    memset(s, 0, sizeof(*s));
    if (!attached_after_start) {
        s->live_bytes = fallback_stats.live_bytes;
        s->peak_bytes = fallback_stats.peak_bytes;
        s->allocs = fallback_stats.allocs;
        s->frees = fallback_stats.frees;
        s->cum_alloc_bytes = fallback_stats.cum_alloc_bytes;
        s->cum_free_bytes = fallback_stats.cum_free_bytes;
    }
    s->pid = (uint64_t)getpid();
    s->version = MPIDBG_HEAP_VERSION;

    if (want_sites) {
        size_t tab_bytes = (size_t)MPIDBG_LIVE_SLOTS * sizeof(struct live_entry);
        void *tab = internal_mmap(NULL, tab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (tab != MAP_FAILED) {
            g_live_tab = (struct live_entry *)tab;
            s->sites_enabled = 1ULL | (attached_after_start ? 2ULL : 0ULL);
            g_sites_on = 1;
        }
        /* Shared block table for WI-079 guard attribution & WI-080 `ptrinfo`. */
        char bpath[540];
        snprintf(bpath, sizeof(bpath), "%s%d.blocks", prefix, (int)getpid());
        int bfd = open_own_shm_file(bpath, sizeof(struct mpidbg_blocks_shm));
        if (bfd >= 0) {
            void *bm = internal_mmap(NULL, sizeof(struct mpidbg_blocks_shm), PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
            if (bm != MAP_FAILED) {
                struct mpidbg_blocks_shm *bs = (struct mpidbg_blocks_shm *)bm;
                memset(bs, 0, sizeof(*bs));
                bs->version = 1;
                bs->cap = MPIDBG_BLOCKS_CAP;
                __atomic_store_n(&bs->magic, MPIDBG_BLOCKS_MAGIC, __ATOMIC_RELEASE);
                g_blocks_shm = bs;
            }
            close(bfd);
        }
    } else if (attached_after_start) {
        s->sites_enabled = 2ULL;
    }

    if (g_hc_flags != 0 && g_live_tab) {
        size_t qbytes = (size_t)QUARANTINE_CAP * sizeof(struct free_entry);
        void *qm = internal_mmap(NULL, qbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (qm != MAP_FAILED) {
            g_quarantine = (struct free_entry *)qm;
        }
        size_t wbytes = (size_t)MPIDBG_LIVE_SLOTS * sizeof(uint32_t);
        void *wm = internal_mmap(NULL, wbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (wm != MAP_FAILED) {
            g_wrapped_live = (uint32_t *)wm;
            g_wrapped_count = 0;
        }
    }

    __atomic_store_n(&s->magic, MPIDBG_HEAP_MAGIC, __ATOMIC_RELEASE);
    stats = s;
    __atomic_store_n(&g_ready, 1, __ATOMIC_RELEASE);
    static int atfork_registered = 0;
    if (!atfork_registered) {
        atfork_registered = 1;
        (void)pthread_atfork(
            heap_tracker_atfork_prepare,
            heap_tracker_atfork_parent,
            heap_tracker_atfork_child
        );
    }
    return 0;
}

static int ht_patch_libc_got(void);

__attribute__((constructor)) static void heap_tracker_init(void) {
    resolve();
    long pg = sysconf(_SC_PAGESIZE);
    if (pg > 0) g_page_size = (size_t)pg;

    volatile uintptr_t stack_anchor = 0;
    g_main_stack_hi = (uintptr_t)&stack_anchor + 4096u;
    dl_iterate_phdr(exe_range_cb, NULL);

    const char *prefix = getenv("MPIDBG_HEAP_PREFIX");
    if (!prefix || !*prefix) return;
    int rc = init_shm_tables(prefix, getenv("MPIDBG_HEAP_CHECK"), 0);
#ifdef MPIDBG_STATIC_WRAP
    /* `--wrap` rewires only the objects linked into this executable; keep libc's free/realloc honest too. */
    if (rc == 0) (void)ht_patch_libc_got();
#else
    (void)rc;
#endif
}

#ifndef MPIDBG_STATIC_WRAP
/* Hidden local entry points used by attach-time PLT/GOT patching (`WI-085`): taking `(void*)malloc`
 * directly inside a `dlopen()`-loaded .so resolves through the .so's GOT to libc's preempting
 * `malloc`, whereas hidden/static functions always resolve PC-relatively to our own hooks! */
static size_t ht_hook_malloc_usable_size(void *p) {
    if (!p || in_bootstrap(p)) return 0;
    resolve();
    if (((g_ready && g_hc_flags) || g_is_forked_child) && g_live_tab && !g_in_hook) {
        g_in_hook = 1;
        ht_lock();
        int idx = find_live_locked((uintptr_t)p);
        size_t out = 0;
        int found = 0;
        if (idx >= 0) {
            out = (size_t)g_live_tab[idx].req_size;
            found = 1;
        }
        ht_unlock();
        g_in_hook = 0;
        if (found) return out;
    }
    return real_malloc_usable_size ? real_malloc_usable_size(p) : 0;
}

size_t malloc_usable_size(void *p) {
    return ht_hook_malloc_usable_size(p);
}
#endif

static void *ht_hook_malloc(size_t n, void *ra) {
    resolve();
    if (!real_malloc) return NULL;
    if (g_outer_ra) {
        ra = g_outer_ra;
        g_outer_ra = NULL;
    }
    if (g_ready && g_hc_flags && !g_in_hook) {
        g_in_hook = 1;
        void *p = checked_alloc(n, 16, 0, ra);
        g_in_hook = 0;
        return p;
    }
    void *p = real_malloc(n);
    if (p && !g_in_hook) {
        g_in_hook = 1;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(p) : n;
        register_alloc(p, p, (uint64_t)sz, (uint64_t)n, WRAP_RAW, 0, (uint64_t)(uintptr_t)p,
                       (uint64_t)((uintptr_t)p + n), ra);
        g_in_hook = 0;
    }
    return p;
}

static void ht_hook_free(void *p, void *ra) {
    if (!p || in_bootstrap(p)) return;
    resolve();
    if (g_is_forked_child && g_live_tab && !g_in_hook) {
        g_in_hook = 1;
        ht_lock();
        int lidx = find_live_locked((uintptr_t)p);
        struct live_entry le;
        int found = 0;
        if (lidx >= 0 && g_live_tab[lidx].wrap_kind != WRAP_MMAP) {
            le = g_live_tab[lidx];
            g_live_tab[lidx].ptr = 1; /* tombstone in child's private COW table */
            found = 1;
        }
        ht_unlock();
        g_in_hook = 0;
        if (found) {
            if (le.wrap_kind == WRAP_GUARD_AFTER || le.wrap_kind == WRAP_GUARD_BEFORE) {
                internal_munmap((void *)le.raw_ptr, (size_t)le.raw_size);
                return;
            }
            if (le.wrap_kind == WRAP_FENCE) {
                real_free((void *)le.raw_ptr);
                return;
            }
        }
        real_free(p);
        return;
    }
    if (g_ready && g_hc_flags && !g_in_hook) {
        g_in_hook = 1;
        checked_free(p, ra);
        g_in_hook = 0;
        return;
    }
    if (!g_in_hook) {
        g_in_hook = 1;
        account_free_plain(p, ra);
        g_in_hook = 0;
    }
    real_free(p);
}

static void *ht_hook_calloc(size_t a, size_t b, void *ra) {
    if (!real_calloc) {
        if (resolving) {
            size_t n = a * b, off = (bootstrap_used + 15u) & ~(size_t)15u;
            if (off + n > sizeof(bootstrap_arena)) return NULL;
            bootstrap_used = off + n;
            memset(bootstrap_arena + off, 0, n);
            return bootstrap_arena + off;
        }
        resolve();
        if (!real_calloc) return NULL;
    }
    if (g_ready && g_hc_flags && !g_in_hook) {
        if (a != 0 && b > SIZE_MAX / a) {
            errno = ENOMEM;
            return NULL;
        }
        g_in_hook = 1;
        void *p = checked_alloc(a * b, 16, 1, ra);
        g_in_hook = 0;
        return p;
    }
    void *p = real_calloc(a, b);
    if (p && !g_in_hook) {
        g_in_hook = 1;
        size_t req = a * b;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(p) : req;
        register_alloc(p, p, (uint64_t)sz, (uint64_t)req, WRAP_RAW, 0, (uint64_t)(uintptr_t)p,
                       (uint64_t)((uintptr_t)p + req), ra);
        g_in_hook = 0;
    }
    return p;
}

static void *ht_hook_realloc(void *old, size_t n, void *ra) {
    resolve();
    if (!old) return ht_hook_malloc(n, ra);
    if (n == 0) {
        ht_hook_free(old, ra);
        return NULL;
    }
    if (in_bootstrap(old)) {
        void *p = ht_hook_malloc(n, ra);
        if (p) memcpy(p, old, n);
        return p;
    }
    if (g_is_forked_child && g_live_tab && !g_in_hook) {
        g_in_hook = 1;
        ht_lock();
        int idx = find_live_locked((uintptr_t)old);
        struct live_entry le;
        int wrapped = 0;
        if (idx >= 0
            && (g_live_tab[idx].wrap_kind == WRAP_FENCE
                || g_live_tab[idx].wrap_kind == WRAP_GUARD_AFTER
                || g_live_tab[idx].wrap_kind == WRAP_GUARD_BEFORE)) {
            le = g_live_tab[idx];
            wrapped = 1;
        }
        ht_unlock();
        if (wrapped) {
            void *np = real_malloc(n);
            if (np) {
                size_t copy_n = (size_t)le.req_size < n ? (size_t)le.req_size : n;
                if (copy_n > 0) memcpy(np, old, copy_n);
                ht_lock();
                int idx2 = find_live_locked((uintptr_t)old);
                if (idx2 >= 0) g_live_tab[idx2].ptr = 1;
                ht_unlock();
                if (le.wrap_kind == WRAP_GUARD_AFTER || le.wrap_kind == WRAP_GUARD_BEFORE) {
                    internal_munmap((void *)le.raw_ptr, (size_t)le.raw_size);
                } else {
                    real_free((void *)le.raw_ptr);
                }
            }
            g_in_hook = 0;
            return np;
        }
        g_in_hook = 0;
        return real_realloc(old, n);
    }
    if (g_ready && g_hc_flags && !g_in_hook) {
        g_in_hook = 1;
        size_t old_sz = 0;
        int tracked = 0;
        ht_lock();
        int idx = find_live_locked((uintptr_t)old);
        if (idx >= 0) {
            old_sz = (size_t)g_live_tab[idx].req_size;
            tracked = 1;
        }
        ht_unlock();
        if (!tracked) {
            old_sz = real_malloc_usable_size ? real_malloc_usable_size(old) : 0;
        }
        void *np = checked_alloc(n, 16, 0, ra);
        if (np) {
            size_t copy_n = old_sz < n ? old_sz : n;
            if (copy_n > 0) memcpy(np, old, copy_n);
            if (tracked) {
                checked_free(old, ra);
            } else {
                real_free(old);
            }
        }
        g_in_hook = 0;
        return np;
    }
    if (!g_in_hook) {
        g_in_hook = 1;
        account_free_plain(old, ra);
        g_in_hook = 0;
    }
    void *p = real_realloc(old, n);
    if (!g_in_hook) {
        g_in_hook = 1;
        void *live_p = p ? p : old;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(live_p) : n;
        register_alloc(live_p, live_p, (uint64_t)sz, (uint64_t)n, WRAP_RAW, 0,
                       (uint64_t)(uintptr_t)live_p, (uint64_t)((uintptr_t)live_p + n), ra);
        g_in_hook = 0;
    }
    return p;
}

static int ht_hook_posix_memalign(void **out, size_t align, size_t n, void *ra) {
    resolve();
    if (g_ready && g_hc_flags && !g_in_hook) {
        if (align < sizeof(void *) || (align & (align - 1u)) != 0) return 22; /* EINVAL */
        g_in_hook = 1;
        void *p = checked_alloc(n, align, 0, ra);
        g_in_hook = 0;
        if (!p) return 12; /* ENOMEM */
        *out = p;
        return 0;
    }
    int rc = real_posix_memalign(out, align, n);
    if (rc == 0 && *out && !g_in_hook) {
        g_in_hook = 1;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(*out) : n;
        register_alloc(*out, *out, (uint64_t)sz, (uint64_t)n, WRAP_RAW, 0,
                       (uint64_t)(uintptr_t)(*out), (uint64_t)((uintptr_t)(*out) + n), ra);
        g_in_hook = 0;
    }
    return rc;
}

static void *ht_hook_aligned_alloc(size_t align, size_t n, void *ra) {
    resolve();
    if (g_ready && g_hc_flags && !g_in_hook) {
        g_in_hook = 1;
        void *p = checked_alloc(n, align, 0, ra);
        g_in_hook = 0;
        return p;
    }
    void *p = real_aligned_alloc(align, n);
    if (p && !g_in_hook) {
        g_in_hook = 1;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(p) : n;
        register_alloc(p, p, (uint64_t)sz, (uint64_t)n, WRAP_RAW, 0, (uint64_t)(uintptr_t)p,
                       (uint64_t)((uintptr_t)p + n), ra);
        g_in_hook = 0;
    }
    return p;
}

static void *ht_hook_memalign(size_t align, size_t n, void *ra) {
    resolve();
    if (g_ready && g_hc_flags && !g_in_hook) {
        g_in_hook = 1;
        void *p = checked_alloc(n, align, 0, ra);
        g_in_hook = 0;
        return p;
    }
    void *p = real_memalign(align, n);
    if (p && !g_in_hook) {
        g_in_hook = 1;
        size_t sz = real_malloc_usable_size ? real_malloc_usable_size(p) : n;
        register_alloc(p, p, (uint64_t)sz, (uint64_t)n, WRAP_RAW, 0, (uint64_t)(uintptr_t)p,
                       (uint64_t)((uintptr_t)p + n), ra);
        g_in_hook = 0;
    }
    return p;
}

void *HT_FN(malloc)(size_t n) { return ht_hook_malloc(n, __builtin_return_address(0)); }
void HT_FN(free)(void *p) { ht_hook_free(p, __builtin_return_address(0)); }
void *HT_FN(calloc)(size_t a, size_t b) { return ht_hook_calloc(a, b, __builtin_return_address(0)); }
void *HT_FN(realloc)(void *old, size_t n) { return ht_hook_realloc(old, n, __builtin_return_address(0)); }
int HT_FN(posix_memalign)(void **out, size_t align, size_t n) {
    return ht_hook_posix_memalign(out, align, n, __builtin_return_address(0));
}
void *HT_FN(aligned_alloc)(size_t align, size_t n) {
    return ht_hook_aligned_alloc(align, n, __builtin_return_address(0));
}
void *HT_FN(memalign)(size_t align, size_t n) {
    return ht_hook_memalign(align, n, __builtin_return_address(0));
}

#ifndef MPIDBG_STATIC_WRAP
/* Static entry points with standard C signatures for PLT/GOT patching (`WI-085`). */
static void *ht_plt_malloc(size_t n) { return ht_hook_malloc(n, __builtin_return_address(0)); }
static void ht_plt_free(void *p) { ht_hook_free(p, __builtin_return_address(0)); }
static void *ht_plt_calloc(size_t a, size_t b) { return ht_hook_calloc(a, b, __builtin_return_address(0)); }
static void *ht_plt_realloc(void *old, size_t n) { return ht_hook_realloc(old, n, __builtin_return_address(0)); }
static int ht_plt_posix_memalign(void **out, size_t align, size_t n) {
    return ht_hook_posix_memalign(out, align, n, __builtin_return_address(0));
}
static void *ht_plt_aligned_alloc(size_t align, size_t n) {
    return ht_hook_aligned_alloc(align, n, __builtin_return_address(0));
}
static void *ht_plt_memalign(size_t align, size_t n) {
    return ht_hook_memalign(align, n, __builtin_return_address(0));
}

/* WI-083: C++ operator new / operator new[] thin passthrough preserving libstdc++
 * bad_alloc/new_handler semantics while forwarding the user caller PC even when
 * libstdc++.so is compiled with -fomit-frame-pointer. */
static void *ht_plt_Znwm(size_t n) {
    resolve();
    if (!real_Znwm) return ht_hook_malloc(n, __builtin_return_address(0));
    void *prev = g_outer_ra;
    if (!prev) g_outer_ra = __builtin_return_address(0);
    void *p = real_Znwm(n);
    g_outer_ra = prev;
    return p;
}

static void *ht_plt_Znam(size_t n) {
    resolve();
    if (!real_Znam) return ht_hook_malloc(n, __builtin_return_address(0));
    void *prev = g_outer_ra;
    if (!prev) g_outer_ra = __builtin_return_address(0);
    void *p = real_Znam(n);
    g_outer_ra = prev;
    return p;
}

void *_Znwm(size_t n) {
    resolve();
    if (!real_Znwm) return ht_hook_malloc(n, __builtin_return_address(0));
    void *prev = g_outer_ra;
    if (!prev) g_outer_ra = __builtin_return_address(0);
    void *p = real_Znwm(n);
    g_outer_ra = prev;
    return p;
}

void *_Znam(size_t n) {
    resolve();
    if (!real_Znam) return ht_hook_malloc(n, __builtin_return_address(0));
    void *prev = g_outer_ra;
    if (!prev) g_outer_ra = __builtin_return_address(0);
    void *p = real_Znam(n);
    g_outer_ra = prev;
    return p;
}
#endif

/* WI-083: track anonymous writable mmap() allocations and corresponding munmap() frees. */
static void account_munmap(void *p, size_t len, void *ra0) {
    (void)len;
    if (!g_sites_on || !g_live_tab) return;
    uint64_t fpcs[MPIDBG_SITE_DEPTH];
    uint32_t fdepth = capture_pcs(fpcs, g_site_depth, ra0);
    ht_lock();
    int idx = find_live_locked((uintptr_t)p);
    if (idx >= 0 && g_live_tab[idx].wrap_kind == WRAP_MMAP) {
        struct live_entry e = g_live_tab[idx];
        g_live_tab[idx].ptr = 1; /* tombstone */
        uint64_t sz = e.req_size;
        if (e.site_idx < MPIDBG_MAX_SITES && stats->sites[e.site_idx].hash == e.site_hash) {
            struct mpidbg_heap_site *s = &stats->sites[e.site_idx];
            s->live_bytes = (sz >= s->live_bytes) ? 0 : (s->live_bytes - sz);
            s->frees += 1;
        }
        if (g_blocks_shm && e.block_slot < MPIDBG_BLOCKS_CAP &&
            g_blocks_shm->recs[e.block_slot].user_addr == (uint64_t)e.ptr) {
            struct mpidbg_block_rec *br = &g_blocks_shm->recs[e.block_slot];
            br->state = BLK_FREED;
            uint32_t fd = fdepth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : fdepth;
            br->free_depth = fd;
            memset(br->free_pcs, 0, sizeof(br->free_pcs));
            if (fd > 0) memcpy(br->free_pcs, fpcs, fd * sizeof(uint64_t));
            br->seq = (uint32_t)(++g_blocks_shm->write_seq);
        }
        ht_unlock();
        if (sz > 0) {
            uint64_t cur = __atomic_load_n(&stats->live_bytes, __ATOMIC_RELAXED);
            while (cur > 0) {
                uint64_t next = (sz >= cur) ? 0 : (cur - sz);
                if (__atomic_compare_exchange_n(&stats->live_bytes, &cur, next, 1, __ATOMIC_RELAXED,
                                                __ATOMIC_RELAXED))
                    break;
            }
            __atomic_fetch_add(&stats->cum_free_bytes, sz, __ATOMIC_RELAXED);
        }
        __atomic_fetch_add(&stats->frees, 1, __ATOMIC_RELAXED);
        return;
    }
    ht_unlock();
}

void *HT_FN(mmap)(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    resolve();
    void *p = internal_mmap(addr, len, prot, flags, fd, off);
    if (p != MAP_FAILED && g_ready && g_track_mmap && !g_in_hook &&
        (flags & MAP_ANONYMOUS) != 0 && (flags & MAP_FIXED) == 0 &&
        (prot & PROT_WRITE) != 0 && len > 0) {
        g_in_hook = 1;
        register_alloc(p, p, (uint64_t)len, (uint64_t)len, WRAP_MMAP, 0,
                       (uint64_t)(uintptr_t)p, (uint64_t)((uintptr_t)p + len),
                       __builtin_return_address(0));
        g_in_hook = 0;
    }
    return p;
}

#ifndef MPIDBG_STATIC_WRAP
void *mmap64(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    resolve();
    void *p = internal_mmap(addr, len, prot, flags, fd, off);
    if (p != MAP_FAILED && g_ready && g_track_mmap && !g_in_hook &&
        (flags & MAP_ANONYMOUS) != 0 && (flags & MAP_FIXED) == 0 &&
        (prot & PROT_WRITE) != 0 && len > 0) {
        g_in_hook = 1;
        register_alloc(p, p, (uint64_t)len, (uint64_t)len, WRAP_MMAP, 0,
                       (uint64_t)(uintptr_t)p, (uint64_t)((uintptr_t)p + len),
                       __builtin_return_address(0));
        g_in_hook = 0;
    }
    return p;
}
#endif

int HT_FN(munmap)(void *addr, size_t len) {
    resolve();
    if (addr && g_ready && g_track_mmap && !g_in_hook) {
        g_in_hook = 1;
        account_munmap(addr, len, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return internal_munmap(addr, len);
}

/* ---- libc `free`/`realloc` GOT patch, shared by attach mode and the static archive (WI-085) ------------
 *
 * A fenced or guarded pointer is not the pointer glibc returned (user = raw + front_pad), so handing it to
 * glibc's own free()/realloc() corrupts the heap. Under LD_PRELOAD that cannot happen, because libc's
 * internal calls resolve to our symbols as well. With attach-time patching or the `--wrap` archive the
 * application's modules are rewired but libc is not, so libc's getline()/getdelim()/argz_add()/
 * reallocarray() would realloc a fenced block as if it were a glibc pointer (PR 15 review).
 *
 * Patching only libc's `free` and `realloc` slots closes that. It is safe because both entry points hand
 * any pointer they do not track straight to glibc, and libc's malloc/calloc/memalign slots stay as they
 * are: libc therefore never owns a fenced block. Every block libc allocates is a plain glibc block, every
 * fenced block belongs to the application, and the application frees it through a patched path. What this
 * cannot cover is a libc routine that frees an application block through an internal call that does not go
 * through the PLT; none is known for glibc's public interfaces. */
static int ht_is_libc_name(const char *name) {
    return name && (strstr(name, "/libc.so") || strstr(name, "libc-"));
}

/* True when `p` is a block this tracker handed out and still records. */
static int ht_is_tracked(void *p) {
    if (!g_live_tab || !g_ready) return 0;
    ht_lock();
    int idx = find_live_locked((uintptr_t)p);
    ht_unlock();
    return idx >= 0;
}

static void ht_libc_free(void *p) {
    if (!p || in_bootstrap(p)) return;
    resolve();
    if (g_in_hook || !ht_is_tracked(p)) {
        if (real_free) real_free(p);
        return;
    }
    ht_hook_free(p, __builtin_return_address(0));
}

static void *ht_libc_realloc(void *old, size_t n) {
    resolve();
    if (!real_realloc) return NULL;
    if (in_bootstrap(old)) return ht_hook_realloc(old, n, __builtin_return_address(0));
    /* realloc(NULL, n) and realloc of a block libc itself owns stay plain glibc blocks. */
    if (!old || g_in_hook || !ht_is_tracked(old)) return real_realloc(old, n);
    return ht_hook_realloc(old, n, __builtin_return_address(0));
}

#ifndef MPIDBG_STATIC_WRAP
static void *lookup_app_hook_fn(const char *sym_name);
#endif

static void *lookup_hook_fn(const char *sym_name, int libc_only) {
    if (!sym_name) return NULL;
    if (libc_only) {
        if (strcmp(sym_name, "free") == 0) return (void *)ht_libc_free;
        if (strcmp(sym_name, "realloc") == 0) return (void *)ht_libc_realloc;
        return NULL;
    }
#ifndef MPIDBG_STATIC_WRAP
    return lookup_app_hook_fn(sym_name);
#else
    return NULL;
#endif
}

static void patch_rela_table(
    uintptr_t base, const Elf64_Rela *relas, size_t rela_bytes,
    const Elf64_Sym *symtab, const char *strtab, int libc_only, int *patched_count
) {
    if (!relas || !symtab || !strtab || rela_bytes == 0) return;
    size_t count = rela_bytes / sizeof(Elf64_Rela);
    for (size_t i = 0; i < count; i++) {
        uint64_t rtype = ELF64_R_TYPE(relas[i].r_info);
#if defined(__x86_64__)
        int is_got = (rtype == R_X86_64_JUMP_SLOT || rtype == R_X86_64_GLOB_DAT);
#elif defined(__aarch64__)
        int is_got = (rtype == R_AARCH64_JUMP_SLOT || rtype == R_AARCH64_GLOB_DAT);
#else
        int is_got = 0;
#endif
        if (!is_got) continue;
        uint64_t sym_idx = ELF64_R_SYM(relas[i].r_info);
        const char *sname = strtab + symtab[sym_idx].st_name;
        void *hook = lookup_hook_fn(sname, libc_only);
        if (!hook) continue;
        uintptr_t slot_addr = base + (uintptr_t)relas[i].r_offset;
        uintptr_t page = slot_addr & ~(uintptr_t)(g_page_size - 1u);
        if (mprotect((void *)page, g_page_size, PROT_READ | PROT_WRITE) == 0) {
            void **slot = (void **)slot_addr;
            if (*slot != hook) {
                __atomic_store_n(slot, hook, __ATOMIC_RELEASE);
                (*patched_count)++;
            }
        }
    }
}

/* Patch the GOT slots of one loaded module (`libc_only`: just free and realloc). */
static void patch_module_got(const struct dl_phdr_info *info, int libc_only, int *patched_count) {
    const Elf64_Dyn *dyn = NULL;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = (const Elf64_Dyn *)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
            break;
        }
    }
    if (!dyn) return;

    const Elf64_Sym *symtab = NULL;
    const char *strtab = NULL;
    const Elf64_Rela *jmprel = NULL;
    size_t jmprel_sz = 0;
    const Elf64_Rela *rela = NULL;
    size_t rela_sz = 0;
    for (; dyn->d_tag != DT_NULL; dyn++) {
        switch (dyn->d_tag) {
            case DT_SYMTAB: symtab = (const Elf64_Sym *)(uintptr_t)dyn->d_un.d_ptr; break;
            case DT_STRTAB: strtab = (const char *)(uintptr_t)dyn->d_un.d_ptr; break;
            case DT_JMPREL: jmprel = (const Elf64_Rela *)(uintptr_t)dyn->d_un.d_ptr; break;
            case DT_PLTRELSZ: jmprel_sz = (size_t)dyn->d_un.d_val; break;
            case DT_RELA: rela = (const Elf64_Rela *)(uintptr_t)dyn->d_un.d_ptr; break;
            case DT_RELASZ: rela_sz = (size_t)dyn->d_un.d_val; break;
            default: break;
        }
    }
    if (info->dlpi_addr != 0) {
        if (symtab && (uintptr_t)symtab < info->dlpi_addr)
            symtab = (const Elf64_Sym *)((uintptr_t)symtab + info->dlpi_addr);
        if (strtab && (uintptr_t)strtab < info->dlpi_addr)
            strtab = (const char *)((uintptr_t)strtab + info->dlpi_addr);
        if (jmprel && (uintptr_t)jmprel < info->dlpi_addr)
            jmprel = (const Elf64_Rela *)((uintptr_t)jmprel + info->dlpi_addr);
        if (rela && (uintptr_t)rela < info->dlpi_addr)
            rela = (const Elf64_Rela *)((uintptr_t)rela + info->dlpi_addr);
    }
    patch_rela_table(info->dlpi_addr, jmprel, jmprel_sz, symtab, strtab, libc_only, patched_count);
    patch_rela_table(info->dlpi_addr, rela, rela_sz, symtab, strtab, libc_only, patched_count);
}

static int patch_libc_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz;
    if (ht_is_libc_name(info->dlpi_name)) patch_module_got(info, 1, (int *)data);
    return 0;
}

/* Returns the number of libc slots patched. */
static int ht_patch_libc_got(void) {
    int patched = 0;
    dl_iterate_phdr(patch_libc_cb, &patched);
    return patched;
}

#ifndef MPIDBG_STATIC_WRAP
static void *ht_plt_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    resolve();
    void *p = internal_mmap(addr, len, prot, flags, fd, off);
    if (p != MAP_FAILED && g_ready && g_track_mmap && !g_in_hook &&
        (flags & MAP_ANONYMOUS) != 0 && (flags & MAP_FIXED) == 0 &&
        (prot & PROT_WRITE) != 0 && len > 0) {
        g_in_hook = 1;
        register_alloc(p, p, (uint64_t)len, (uint64_t)len, WRAP_MMAP, 0,
                       (uint64_t)(uintptr_t)p, (uint64_t)((uintptr_t)p + len),
                       __builtin_return_address(0));
        g_in_hook = 0;
    }
    return p;
}

static int ht_plt_munmap(void *addr, size_t len) {
    resolve();
    if (addr && g_ready && g_track_mmap && !g_in_hook) {
        g_in_hook = 1;
        account_munmap(addr, len, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return internal_munmap(addr, len);
}

/* WI-085: attach-time PLT/GOT hot-patching so dlopen()'d heap_tracker intercepts allocations
 * in already-running processes without LD_PRELOAD. */
static void *lookup_app_hook_fn(const char *sym_name) {
    if (!sym_name) return NULL;
    if (strcmp(sym_name, "malloc") == 0) return (void *)ht_plt_malloc;
    if (strcmp(sym_name, "free") == 0) return (void *)ht_plt_free;
    if (strcmp(sym_name, "calloc") == 0) return (void *)ht_plt_calloc;
    if (strcmp(sym_name, "realloc") == 0) return (void *)ht_plt_realloc;
    if (strcmp(sym_name, "posix_memalign") == 0) return (void *)ht_plt_posix_memalign;
    if (strcmp(sym_name, "aligned_alloc") == 0) return (void *)ht_plt_aligned_alloc;
    if (strcmp(sym_name, "memalign") == 0) return (void *)ht_plt_memalign;
    if (strcmp(sym_name, "malloc_usable_size") == 0) return (void *)ht_hook_malloc_usable_size;
    if (strcmp(sym_name, "mmap") == 0) return (void *)ht_plt_mmap;
    if (strcmp(sym_name, "mmap64") == 0) return (void *)ht_plt_mmap;
    if (strcmp(sym_name, "munmap") == 0) return (void *)ht_plt_munmap;
    if (strcmp(sym_name, "_Znwm") == 0) return (void *)ht_plt_Znwm;
    if (strcmp(sym_name, "_Znam") == 0) return (void *)ht_plt_Znam;
    return NULL;
}

static int patch_elf_plt_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz;
    const char *name = info->dlpi_name ? info->dlpi_name : "";
    /* libc gets the restricted free/realloc-only patch (ht_patch_libc_got); ld-linux, the vdso, libdl,
     * libpthread and ourselves are left alone. */
    if (strstr(name, "libmpidbg_heap_tracker") || ht_is_libc_name(name) ||
        strstr(name, "ld-linux") || strstr(name, "linux-vdso") ||
        strstr(name, "libdl.so") || strstr(name, "libpthread.so")) {
        return 0;
    }
    patch_module_got(info, 0, (int *)data);
    return 0;
}

/* Entry point invoked via GDB inferior call on an already-running attached process (`WI-085`).
 * Returns the number of patched PLT/GOT entries (>= 0), or negative on failure. */
int mpidbg_heap_attach_init(const char *prefix, const char *check_spec) {
    g_in_hook = 1;
    resolve();
    long pg = sysconf(_SC_PAGESIZE);
    if (pg > 0) g_page_size = (size_t)pg;
    volatile uintptr_t stack_anchor = 0;
    if (g_main_stack_hi == 0) {
        g_main_stack_hi = (uintptr_t)&stack_anchor + (1ULL << 20);
    }
    dl_iterate_phdr(exe_range_cb, NULL);

    if (!g_ready) {
        int rc = init_shm_tables(prefix, (check_spec && *check_spec) ? check_spec : NULL, 1);
        if (rc != 0) {
            g_in_hook = 0;
            return rc;
        }
    }
    int patched = 0;
    dl_iterate_phdr(patch_elf_plt_cb, &patched);
    patched += ht_patch_libc_got();
    g_in_hook = 0;
    return patched;
}

/* ============================================================================
 * WI-082: Zero-dependency CUDA & HIP GPU memory tracking (`${MPIDBG_HEAP_PREFIX}<pid>.gpu`)
 * ============================================================================ */
#define MPIDBG_GPU_MAGIC     0x4d5044424750554dULL /* "MPDBGPUM" */
#define MPIDBG_GPU_VERSION   1ULL
#define MPIDBG_GPU_MAX_DEVS  16u
#define MPIDBG_GPU_MAX_SITES 512u
#define MPIDBG_GPU_LIVE_CAP  16384u /* power of 2 */

#define GPU_KIND_DEVICE  0u
#define GPU_KIND_MANAGED 1u
#define GPU_KIND_PINNED  2u

struct mpidbg_gpu_dev {
    uint64_t live_bytes;
    uint64_t peak_bytes;
    uint64_t cum_alloc_bytes;
    uint64_t cum_free_bytes;
    uint64_t allocs;
    uint64_t frees;
    uint64_t managed_live_bytes;
    uint64_t pinned_live_bytes;
}; /* 64 B */

struct mpidbg_gpu_site {
    uint64_t hash;
    uint64_t live_bytes;
    uint64_t cum_bytes;
    uint64_t allocs;
    uint64_t frees;
    uint32_t device_id;
    uint32_t alloc_kind;
    uint32_t depth;
    uint32_t pad;
    uint64_t pcs[MPIDBG_SITE_DEPTH];
}; /* 120 B */

struct mpidbg_gpu_stats {
    uint64_t magic;
    uint64_t version;
    uint64_t pid;
    uint64_t backend; /* bit0 = CUDA, bit1 = HIP */
    uint64_t device_count;
    uint64_t site_count;
    uint64_t total_live_bytes;
    uint64_t total_peak_bytes;
    struct mpidbg_gpu_dev devs[MPIDBG_GPU_MAX_DEVS];
    struct mpidbg_gpu_site sites[MPIDBG_GPU_MAX_SITES];
};

_Static_assert(sizeof(struct mpidbg_gpu_dev) == 64, "gpu dev layout");
_Static_assert(sizeof(struct mpidbg_gpu_site) == 120, "gpu site layout");
_Static_assert(offsetof(struct mpidbg_gpu_stats, devs) == 64, "gpu header layout");
_Static_assert(offsetof(struct mpidbg_gpu_stats, sites) == 64 + 16 * 64, "gpu sites layout");

struct gpu_live_entry {
    uintptr_t ptr; /* 0 = empty, 1 = tombstone */
    uint64_t size;
    uint64_t site_hash;
    uint32_t device_id;
    uint32_t alloc_kind;
    uint32_t site_idx;
    uint32_t block_slot;
};

static struct mpidbg_gpu_stats *g_gpu_stats = NULL;
static struct gpu_live_entry *g_gpu_live = NULL;
static volatile int g_gpu_lock = 0;

static inline void gpu_lock(void) {
    while (__atomic_test_and_set(&g_gpu_lock, __ATOMIC_ACQUIRE)) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
}

static inline void gpu_unlock(void) {
    __atomic_clear(&g_gpu_lock, __ATOMIC_RELEASE);
}

static void gpu_shm_init_locked(void) {
    if (g_gpu_stats) return;
    const char *prefix = g_prefix_buf[0] ? g_prefix_buf : getenv("MPIDBG_HEAP_PREFIX");
    if (!prefix || !*prefix) return;
    char gpath[540];
    int n = snprintf(gpath, sizeof(gpath), "%s%d.gpu", prefix, (int)getpid());
    if (n <= 0 || (size_t)n >= sizeof(gpath)) return;
    int fd = open_own_shm_file(gpath, sizeof(struct mpidbg_gpu_stats));
    if (fd < 0) return;
    void *m = internal_mmap(NULL, sizeof(struct mpidbg_gpu_stats), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return;
    struct mpidbg_gpu_stats *gs = (struct mpidbg_gpu_stats *)m;
    memset(gs, 0, sizeof(*gs));
    gs->version = MPIDBG_GPU_VERSION;
    gs->pid = (uint64_t)getpid();
    __atomic_store_n(&gs->magic, MPIDBG_GPU_MAGIC, __ATOMIC_RELEASE);

    size_t lbytes = (size_t)MPIDBG_GPU_LIVE_CAP * sizeof(struct gpu_live_entry);
    void *lm = internal_mmap(NULL, lbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (lm != MAP_FAILED) {
        g_gpu_live = (struct gpu_live_entry *)lm;
    }
    g_gpu_stats = gs;
}

static void gpu_record_alloc(
    void *dev_ptr, uint64_t size, uint32_t dev_id, uint32_t alloc_kind, uint64_t backend_bit, void *ra0
) {
    if (!dev_ptr || size == 0) return;
    uint64_t pcs[MPIDBG_SITE_DEPTH];
    memset(pcs, 0, sizeof(pcs));
    uint32_t depth = capture_pcs(pcs, g_site_depth, ra0);
    uint64_t h = depth > 0 ? hash_pcs(pcs, depth) : 1ULL;
    h ^= ((uint64_t)dev_id << 48) ^ ((uint64_t)alloc_kind << 56);
    if (h == 0) h = 1ULL;

    if (dev_id >= MPIDBG_GPU_MAX_DEVS) dev_id = MPIDBG_GPU_MAX_DEVS - 1u;

    /* Record in `.blocks` shm so `ptrinfo` classifies GPU pointers cleanly (`WI-080` + `WI-082`). */
    uint32_t bslot = UINT32_MAX;
    if (g_blocks_shm) {
        ht_lock();
        bslot = blocks_shm_record_alloc_locked(
            (uintptr_t)dev_ptr, size, (uint64_t)(uintptr_t)dev_ptr,
            (uint64_t)((uintptr_t)dev_ptr + size), BLK_GPU_LIVE, pcs, depth, 1
        );
        ht_unlock();
    }

    gpu_lock();
    gpu_shm_init_locked();
    if (!g_gpu_stats) {
        gpu_unlock();
        return;
    }
    g_gpu_stats->backend |= backend_bit;
    if ((uint64_t)(dev_id + 1u) > g_gpu_stats->device_count) {
        g_gpu_stats->device_count = (uint64_t)(dev_id + 1u);
    }
    struct mpidbg_gpu_dev *d = &g_gpu_stats->devs[dev_id];
    d->live_bytes += size;
    if (d->live_bytes > d->peak_bytes) d->peak_bytes = d->live_bytes;
    d->cum_alloc_bytes += size;
    d->allocs += 1;
    if (alloc_kind == GPU_KIND_MANAGED) d->managed_live_bytes += size;
    else if (alloc_kind == GPU_KIND_PINNED) d->pinned_live_bytes += size;

    g_gpu_stats->total_live_bytes += size;
    if (g_gpu_stats->total_live_bytes > g_gpu_stats->total_peak_bytes) {
        g_gpu_stats->total_peak_bytes = g_gpu_stats->total_live_bytes;
    }

    /* Upsert GPU allocation site */
    int sidx = -1;
    uint32_t smask = MPIDBG_GPU_MAX_SITES - 1u;
    uint32_t start = (uint32_t)(h & smask);
    for (uint32_t p = 0; p < MPIDBG_GPU_MAX_SITES; p++) {
        uint32_t idx = (start + p) & smask;
        struct mpidbg_gpu_site *st = &g_gpu_stats->sites[idx];
        if (st->hash == 0) {
            st->hash = h;
            st->device_id = dev_id;
            st->alloc_kind = alloc_kind;
            st->depth = depth;
            memcpy(st->pcs, pcs, sizeof(pcs));
            st->live_bytes = 0;
            st->cum_bytes = 0;
            st->allocs = 0;
            st->frees = 0;
            g_gpu_stats->site_count++;
            sidx = (int)idx;
            break;
        }
        if (st->hash == h && st->device_id == dev_id && st->alloc_kind == alloc_kind &&
            st->depth == depth && memcmp(st->pcs, pcs, depth * sizeof(uint64_t)) == 0) {
            sidx = (int)idx;
            break;
        }
    }
    if (sidx >= 0) {
        struct mpidbg_gpu_site *st = &g_gpu_stats->sites[sidx];
        st->live_bytes += size;
        st->cum_bytes += size;
        st->allocs += 1;
    }

    if (g_gpu_live) {
        uintptr_t key = (uintptr_t)dev_ptr;
        uint32_t lmask = MPIDBG_GPU_LIVE_CAP - 1u;
        uint32_t lstart = (uint32_t)(hash_ptr(key) & lmask);
        int first_tomb = -1;
        int dst = -1;
        for (uint32_t p = 0; p < 128; p++) {
            uint32_t idx = (lstart + p) & lmask;
            uintptr_t cur = g_gpu_live[idx].ptr;
            if (cur == 0) {
                dst = first_tomb >= 0 ? first_tomb : (int)idx;
                break;
            }
            if (cur == 1 && first_tomb < 0) first_tomb = (int)idx;
            else if (cur == key) { dst = (int)idx; break; }
        }
        if (dst < 0 && first_tomb >= 0) dst = first_tomb;
        if (dst >= 0) {
            struct gpu_live_entry *le = &g_gpu_live[dst];
            le->ptr = key;
            le->size = size;
            le->site_hash = h;
            le->device_id = dev_id;
            le->alloc_kind = alloc_kind;
            le->site_idx = sidx >= 0 ? (uint32_t)sidx : UINT32_MAX;
            le->block_slot = bslot;
        }
    }
    gpu_unlock();
}

static void gpu_record_free(void *dev_ptr, void *ra0) {
    if (!dev_ptr) return;
    uint64_t fpcs[MPIDBG_SITE_DEPTH];
    memset(fpcs, 0, sizeof(fpcs));
    uint32_t fdepth = g_blocks_shm ? capture_pcs(fpcs, MPIDBG_BLK_PCS, ra0) : 0;

    uint32_t bslot = UINT32_MAX;
    uintptr_t key = (uintptr_t)dev_ptr;

    gpu_lock();
    if (!g_gpu_stats || !g_gpu_live) {
        gpu_unlock();
        return;
    }
    uint32_t lmask = MPIDBG_GPU_LIVE_CAP - 1u;
    uint32_t lstart = (uint32_t)(hash_ptr(key) & lmask);
    for (uint32_t p = 0; p < 128; p++) {
        uint32_t idx = (lstart + p) & lmask;
        uintptr_t cur = g_gpu_live[idx].ptr;
        if (cur == 0) break;
        if (cur == key) {
            struct gpu_live_entry le = g_gpu_live[idx];
            g_gpu_live[idx].ptr = 1; /* tombstone */
            bslot = le.block_slot;
            if (le.device_id < MPIDBG_GPU_MAX_DEVS) {
                struct mpidbg_gpu_dev *d = &g_gpu_stats->devs[le.device_id];
                d->live_bytes = (d->live_bytes >= le.size) ? (d->live_bytes - le.size) : 0;
                d->cum_free_bytes += le.size;
                d->frees += 1;
                if (le.alloc_kind == GPU_KIND_MANAGED) {
                    d->managed_live_bytes = (d->managed_live_bytes >= le.size) ? (d->managed_live_bytes - le.size) : 0;
                } else if (le.alloc_kind == GPU_KIND_PINNED) {
                    d->pinned_live_bytes = (d->pinned_live_bytes >= le.size) ? (d->pinned_live_bytes - le.size) : 0;
                }
            }
            g_gpu_stats->total_live_bytes = (g_gpu_stats->total_live_bytes >= le.size)
                ? (g_gpu_stats->total_live_bytes - le.size) : 0;
            if (le.site_idx < MPIDBG_GPU_MAX_SITES && g_gpu_stats->sites[le.site_idx].hash == le.site_hash) {
                struct mpidbg_gpu_site *st = &g_gpu_stats->sites[le.site_idx];
                st->live_bytes = (st->live_bytes >= le.size) ? (st->live_bytes - le.size) : 0;
                st->frees += 1;
            }
            break;
        }
    }
    gpu_unlock();

    if (g_blocks_shm && bslot < MPIDBG_BLOCKS_CAP) {
        ht_lock();
        struct mpidbg_block_rec *br = &g_blocks_shm->recs[bslot];
        if (br->user_addr == (uint64_t)key) {
            br->state = BLK_GPU_FREED;
            br->free_depth = fdepth > MPIDBG_BLK_PCS ? MPIDBG_BLK_PCS : fdepth;
            memset(br->free_pcs, 0, sizeof(br->free_pcs));
            if (br->free_depth > 0) memcpy(br->free_pcs, fpcs, br->free_depth * sizeof(uint64_t));
            br->seq = (uint32_t)(++g_blocks_shm->write_seq);
        }
        ht_unlock();
    }
}

static uint32_t current_cuda_device(void) {
    static int (*real_cudaGetDevice)(int *) = NULL;
    if (!real_cudaGetDevice) {
        real_cudaGetDevice = (int (*)(int *))dlsym(RTLD_NEXT, "cudaGetDevice");
    }
    int dev = 0;
    if (real_cudaGetDevice && real_cudaGetDevice(&dev) == 0 && dev >= 0) {
        return (uint32_t)dev;
    }
    return 0;
}

static uint32_t current_hip_device(void) {
    static int (*real_hipGetDevice)(int *) = NULL;
    if (!real_hipGetDevice) {
        real_hipGetDevice = (int (*)(int *))dlsym(RTLD_NEXT, "hipGetDevice");
    }
    int dev = 0;
    if (real_hipGetDevice && real_hipGetDevice(&dev) == 0 && dev >= 0) {
        return (uint32_t)dev;
    }
    return 0;
}

/* CUDA Runtime API interposers (zero compile-time CUDA dependency; resolved via RTLD_NEXT). */
int cudaMalloc(void **devPtr, size_t size) {
    static int (*real_fn)(void **, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t))dlsym(RTLD_NEXT, "cudaMalloc");
    if (!real_fn) return 1;
    int rc = real_fn(devPtr, size);
    if (rc == 0 && devPtr && *devPtr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*devPtr, (uint64_t)size, current_cuda_device(), GPU_KIND_DEVICE, 1ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cudaMallocPitch(void **devPtr, size_t *pitch, size_t width, size_t height) {
    static int (*real_fn)(void **, size_t *, size_t, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t *, size_t, size_t))dlsym(RTLD_NEXT, "cudaMallocPitch");
    if (!real_fn) return 1;
    int rc = real_fn(devPtr, pitch, width, height);
    if (rc == 0 && devPtr && *devPtr && !g_in_hook) {
        g_in_hook = 1;
        uint64_t bytes = (pitch && *pitch > 0) ? (uint64_t)(*pitch) * (uint64_t)height : (uint64_t)width * (uint64_t)height;
        gpu_record_alloc(*devPtr, bytes, current_cuda_device(), GPU_KIND_DEVICE, 1ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cudaMallocManaged(void **devPtr, size_t size, unsigned int flags) {
    static int (*real_fn)(void **, size_t, unsigned int) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t, unsigned int))dlsym(RTLD_NEXT, "cudaMallocManaged");
    if (!real_fn) return 1;
    int rc = real_fn(devPtr, size, flags);
    if (rc == 0 && devPtr && *devPtr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*devPtr, (uint64_t)size, current_cuda_device(), GPU_KIND_MANAGED, 1ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cudaMallocHost(void **ptr, size_t size) {
    static int (*real_fn)(void **, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t))dlsym(RTLD_NEXT, "cudaMallocHost");
    if (!real_fn) return 1;
    int rc = real_fn(ptr, size);
    if (rc == 0 && ptr && *ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*ptr, (uint64_t)size, current_cuda_device(), GPU_KIND_PINNED, 1ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cudaHostAlloc(void **pHost, size_t size, unsigned int flags) {
    static int (*real_fn)(void **, size_t, unsigned int) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t, unsigned int))dlsym(RTLD_NEXT, "cudaHostAlloc");
    if (!real_fn) return 1;
    int rc = real_fn(pHost, size, flags);
    if (rc == 0 && pHost && *pHost && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*pHost, (uint64_t)size, current_cuda_device(), GPU_KIND_PINNED, 1ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cudaFree(void *devPtr) {
    static int (*real_fn)(void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *))dlsym(RTLD_NEXT, "cudaFree");
    if (!real_fn) return 1;
    if (devPtr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(devPtr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(devPtr);
}

int cudaFreeHost(void *ptr) {
    static int (*real_fn)(void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *))dlsym(RTLD_NEXT, "cudaFreeHost");
    if (!real_fn) return 1;
    if (ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(ptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(ptr);
}

int cudaMallocAsync(void **devPtr, size_t size, void *stream) {
    static int (*real_fn)(void **, size_t, void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t, void *))dlsym(RTLD_NEXT, "cudaMallocAsync");
    if (!real_fn) return 1;
    int rc = real_fn(devPtr, size, stream);
    if (rc == 0 && devPtr && *devPtr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*devPtr, (uint64_t)size, current_cuda_device(), GPU_KIND_DEVICE, 1ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cudaFreeAsync(void *devPtr, void *stream) {
    static int (*real_fn)(void *, void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *, void *))dlsym(RTLD_NEXT, "cudaFreeAsync");
    if (!real_fn) return 1;
    if (devPtr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(devPtr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(devPtr, stream);
}

/* CUDA Driver API interposers (`CUdeviceptr` is `unsigned long long` on 64-bit Linux). */
int cuMemAlloc_v2(unsigned long long *dptr, size_t bytesize) {
    static int (*real_fn)(unsigned long long *, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(unsigned long long *, size_t))dlsym(RTLD_NEXT, "cuMemAlloc_v2");
    if (!real_fn) return 1;
    int rc = real_fn(dptr, bytesize);
    if (rc == 0 && dptr && *dptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc((void *)(uintptr_t)*dptr, (uint64_t)bytesize, current_cuda_device(),
                         GPU_KIND_DEVICE, 1ULL, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cuMemAlloc(unsigned long long *dptr, size_t bytesize) {
    static int (*real_fn)(unsigned long long *, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(unsigned long long *, size_t))dlsym(RTLD_NEXT, "cuMemAlloc");
    if (!real_fn) return cuMemAlloc_v2(dptr, bytesize);
    int rc = real_fn(dptr, bytesize);
    if (rc == 0 && dptr && *dptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc((void *)(uintptr_t)*dptr, (uint64_t)bytesize, current_cuda_device(),
                         GPU_KIND_DEVICE, 1ULL, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int cuMemFree_v2(unsigned long long dptr) {
    static int (*real_fn)(unsigned long long) = NULL;
    if (!real_fn) real_fn = (int (*)(unsigned long long))dlsym(RTLD_NEXT, "cuMemFree_v2");
    if (!real_fn) return 1;
    if (dptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free((void *)(uintptr_t)dptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(dptr);
}

int cuMemFree(unsigned long long dptr) {
    static int (*real_fn)(unsigned long long) = NULL;
    if (!real_fn) real_fn = (int (*)(unsigned long long))dlsym(RTLD_NEXT, "cuMemFree");
    if (!real_fn) return cuMemFree_v2(dptr);
    if (dptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free((void *)(uintptr_t)dptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(dptr);
}

/* HIP Runtime API interposers (ROCm / LUMI / Cray EX, zero compile-time HIP dependency). */
int hipMalloc(void **ptr, size_t size) {
    static int (*real_fn)(void **, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t))dlsym(RTLD_NEXT, "hipMalloc");
    if (!real_fn) return 1;
    int rc = real_fn(ptr, size);
    if (rc == 0 && ptr && *ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*ptr, (uint64_t)size, current_hip_device(), GPU_KIND_DEVICE, 2ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int hipMallocPitch(void **ptr, size_t *pitch, size_t width, size_t height) {
    static int (*real_fn)(void **, size_t *, size_t, size_t) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t *, size_t, size_t))dlsym(RTLD_NEXT, "hipMallocPitch");
    if (!real_fn) return 1;
    int rc = real_fn(ptr, pitch, width, height);
    if (rc == 0 && ptr && *ptr && !g_in_hook) {
        g_in_hook = 1;
        uint64_t bytes = (pitch && *pitch > 0) ? (uint64_t)(*pitch) * (uint64_t)height : (uint64_t)width * (uint64_t)height;
        gpu_record_alloc(*ptr, bytes, current_hip_device(), GPU_KIND_DEVICE, 2ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int hipMallocManaged(void **ptr, size_t size, unsigned int flags) {
    static int (*real_fn)(void **, size_t, unsigned int) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t, unsigned int))dlsym(RTLD_NEXT, "hipMallocManaged");
    if (!real_fn) return 1;
    int rc = real_fn(ptr, size, flags);
    if (rc == 0 && ptr && *ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*ptr, (uint64_t)size, current_hip_device(), GPU_KIND_MANAGED, 2ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int hipHostMalloc(void **ptr, size_t size, unsigned int flags) {
    static int (*real_fn)(void **, size_t, unsigned int) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t, unsigned int))dlsym(RTLD_NEXT, "hipHostMalloc");
    if (!real_fn) return 1;
    int rc = real_fn(ptr, size, flags);
    if (rc == 0 && ptr && *ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*ptr, (uint64_t)size, current_hip_device(), GPU_KIND_PINNED, 2ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int hipFree(void *ptr) {
    static int (*real_fn)(void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *))dlsym(RTLD_NEXT, "hipFree");
    if (!real_fn) return 1;
    if (ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(ptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(ptr);
}

int hipHostFree(void *ptr) {
    static int (*real_fn)(void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *))dlsym(RTLD_NEXT, "hipHostFree");
    if (!real_fn) return 1;
    if (ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(ptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(ptr);
}

int hipFreeHost(void *ptr) {
    static int (*real_fn)(void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *))dlsym(RTLD_NEXT, "hipFreeHost");
    if (!real_fn) return 1;
    if (ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(ptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(ptr);
}

int hipMallocAsync(void **ptr, size_t size, void *stream) {
    static int (*real_fn)(void **, size_t, void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void **, size_t, void *))dlsym(RTLD_NEXT, "hipMallocAsync");
    if (!real_fn) return 1;
    int rc = real_fn(ptr, size, stream);
    if (rc == 0 && ptr && *ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_alloc(*ptr, (uint64_t)size, current_hip_device(), GPU_KIND_DEVICE, 2ULL,
                         __builtin_return_address(0));
        g_in_hook = 0;
    }
    return rc;
}

int hipFreeAsync(void *ptr, void *stream) {
    static int (*real_fn)(void *, void *) = NULL;
    if (!real_fn) real_fn = (int (*)(void *, void *))dlsym(RTLD_NEXT, "hipFreeAsync");
    if (!real_fn) return 1;
    if (ptr && !g_in_hook) {
        g_in_hook = 1;
        gpu_record_free(ptr, __builtin_return_address(0));
        g_in_hook = 0;
    }
    return real_fn(ptr, stream);
}
#endif

static void save_maps_snapshot(const char *prefix, int pid) {
    char mpath[540];
    int n = snprintf(mpath, sizeof(mpath), "%s%d.maps", prefix, pid);
    if (n <= 0 || (size_t)n >= sizeof(mpath)) return;
    int in_fd = open("/proc/self/maps", O_RDONLY);
    if (in_fd < 0) return;
    int out_fd = open_new_private_file(mpath);
    if (out_fd < 0) {
        close(in_fd);
        return;
    }
    char buf[4096];
    for (;;) {
        ssize_t r = read(in_fd, buf, sizeof(buf));
        if (r <= 0) break;
        ssize_t off = 0;
        while (off < r) {
            ssize_t w = write(out_fd, buf + off, (size_t)(r - off));
            if (w <= 0) break;
            off += w;
        }
    }
    close(out_fd);
    close(in_fd);
}

__attribute__((destructor)) static void heap_tracker_fini(void) {
    const char *prefix = g_prefix_buf[0] ? g_prefix_buf : getenv("MPIDBG_HEAP_PREFIX");
    if (prefix && *prefix && stats != &fallback_stats) {
        g_in_hook = 1;
        if (g_hc_flags && !g_err_reported) {
            /* Final consistency check at exit before teardown finishes. */
            run_consistency_check(__builtin_return_address(0));
        }
        int need_maps = (g_sites_on && __atomic_load_n(&stats->live_bytes, __ATOMIC_RELAXED) > 0);
#ifndef MPIDBG_STATIC_WRAP
        if (g_gpu_stats) {
            if (g_gpu_stats->total_live_bytes > 0) need_maps = 1;
            __atomic_store_n(&g_gpu_stats->pid, 0, __ATOMIC_RELEASE);
        }
#endif
        if (need_maps) {
            save_maps_snapshot(prefix, (int)getpid());
        }
        __atomic_store_n(&stats->pid, 0, __ATOMIC_RELEASE);
        const char *wait_ack = getenv("MPIDBG_HEAP_EXIT_ACK");
        if (wait_ack && wait_ack[0] == '1') {
            /* Give the node daemon time to symbolize & push final exit heap/GPU stats before
             * this process exits and Slurm proctrack/cgroup tears down the step daemon (cap 1.5s). */
            for (int i = 0; i < 300; i++) {
                if (__atomic_load_n(&stats->sites_enabled, __ATOMIC_ACQUIRE) & 4ULL) break;
                usleep(5000);
            }
        }
        g_in_hook = 0;
    }
}
