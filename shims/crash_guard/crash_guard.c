/*
 * mpidbg `libmpidbg_crash_guard.so` — Tiny dependency-free C11 LD_PRELOAD shim (WI-007).
 *
 * Responsibilities:
 * 1. Suppress N-way parallel core-dump storms on shared Lustre/GPFS/NFS filesystems via
 *    `setrlimit(RLIMIT_CORE, {0, 0})` while keeping `PR_SET_DUMPABLE = 1` so `mpidbg-daemon`
 *    and `gdb` can attach cleanly via `ptrace`.
 * 2. Intercept fatal synchronous/abort signals (`SIGSEGV`, `SIGFPE`, `SIGBUS`, `SIGILL`, `SIGABRT`)
 *    on a dedicated `sigaltstack` using async-signal-safe syscalls, atomically write
 *    `/tmp/mpidbg-crash-<pid>.info`, and freeze the faulting rank via `SIGSTOP` with its full
 *    call stack intact.
 * 3. Interpose `MPI_Init` / `MPI_Init_thread` (re-asserting handlers if MPI/fabric libraries
 *    overwrote them) and `MPI_Abort` (holding aborting ranks before PRRTE/Slurm tears down the job).
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <link.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <ucontext.h>
#include <unistd.h>

static unsigned char g_altstack_mem[65536];
static volatile sig_atomic_t g_in_crash_handler = 0;

static size_t cg_strlen(const char *s) {
    size_t n = 0;
    while (s[n] != '\0') {
        n++;
    }
    return n;
}

static char *cg_append_str(char *dst, char *end, const char *s) {
    while (*s != '\0' && dst < end) {
        *dst++ = *s++;
    }
    return dst;
}

static char *cg_append_u64_dec(char *dst, char *end, uint64_t val) {
    char tmp[24];
    int i = 0;
    if (val == 0) {
        if (dst < end) {
            *dst++ = '0';
        }
        return dst;
    }
    while (val > 0 && i < (int)sizeof(tmp)) {
        tmp[i++] = (char)('0' + (val % 10));
        val /= 10;
    }
    while (i > 0 && dst < end) {
        *dst++ = tmp[--i];
    }
    return dst;
}

static char *cg_append_u64_hex(char *dst, char *end, uint64_t val) {
    static const char hex[] = "0123456789abcdef";
    dst = cg_append_str(dst, end, "0x");
    if (val == 0) {
        if (dst < end) {
            *dst++ = '0';
        }
        return dst;
    }
    int started = 0;
    for (int shift = 60; shift >= 0; shift -= 4) {
        unsigned int nib = (unsigned int)((val >> shift) & 0xfU);
        if (nib != 0 || started) {
            started = 1;
            if (dst < end) {
                *dst++ = hex[nib];
            }
        }
    }
    return dst;
}

static const char *cg_sig_name(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV";
        case SIGFPE:  return "SIGFPE";
        case SIGBUS:  return "SIGBUS";
        case SIGILL:  return "SIGILL";
        case SIGABRT: return "SIGABRT";
        default:      return "SIGFATAL";
    }
}

static const char *cg_sig_meaning(int sig) {
    switch (sig) {
        case SIGSEGV: return "Segmentation fault";
        case SIGFPE:  return "Floating-point exception";
        case SIGBUS:  return "Bus error";
        case SIGILL:  return "Illegal instruction";
        case SIGABRT: return "Aborted";
        default:      return "Fatal signal";
    }
}

/* Opens `path` as a fresh private file. The marker files live in the world-writable /tmp under names built from the
 * pid, so never follow a symlink or reuse a file someone else pre-created: a stale file of ours (pid reuse) is
 * unlinked first, and O_EXCL|O_NOFOLLOW makes the open fail on anything that is left (the report is then lost, but
 * it cannot be redirected or forged). Async-signal-safe: only unlink and open. */
static int cg_open_private(const char *path) {
    (void)unlink(path);
    return open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
}

static void cg_write_crash_file_and_stop(
    const char *sig_name,
    const char *meaning,
    uint64_t fault_addr,
    uint64_t fault_pc
) {
    pid_t pid = (pid_t)syscall(SYS_getpid);

    char tmp_path[96];
    char final_path[96];
    char *p = tmp_path;
    char *pend = tmp_path + sizeof(tmp_path) - 1;
    p = cg_append_str(p, pend, "/tmp/mpidbg-crash-");
    p = cg_append_u64_dec(p, pend, (uint64_t)pid);
    p = cg_append_str(p, pend, ".info.tmp");
    *p = '\0';

    p = final_path;
    pend = final_path + sizeof(final_path) - 1;
    p = cg_append_str(p, pend, "/tmp/mpidbg-crash-");
    p = cg_append_u64_dec(p, pend, (uint64_t)pid);
    p = cg_append_str(p, pend, ".info");
    *p = '\0';

    char body[256];
    char *b = body;
    char *bend = body + sizeof(body) - 1;
    b = cg_append_str(b, bend, sig_name);
    b = cg_append_str(b, bend, "\n");
    b = cg_append_str(b, bend, meaning);
    b = cg_append_str(b, bend, " (addr=");
    b = cg_append_u64_hex(b, bend, fault_addr);
    b = cg_append_str(b, bend, ", pc=");
    b = cg_append_u64_hex(b, bend, fault_pc);
    b = cg_append_str(b, bend, ")\n");
    b = cg_append_u64_hex(b, bend, fault_pc);
    b = cg_append_str(b, bend, "\n");
    *b = '\0';

    int fd = cg_open_private(tmp_path);
    if (fd >= 0) {
        size_t len = cg_strlen(body);
        ssize_t _unused = write(fd, body, len);
        (void)_unused;
        close(fd);
        (void)rename(tmp_path, final_path);
    }

    /* Freeze the entire rank thread-group in place for mpidbg-daemon / GDB inspection! */
    syscall(SYS_kill, pid, SIGSTOP);
}

__attribute__((noinline))
void mpidbg_crash_guard_signal_handler(int sig, siginfo_t *info, void *uctx) {
    if (g_in_crash_handler) {
        syscall(SYS_kill, (pid_t)syscall(SYS_getpid), SIGSTOP);
        return;
    }
    g_in_crash_handler = 1;

    uint64_t fault_addr = (info != NULL) ? (uint64_t)(uintptr_t)info->si_addr : 0ULL;
    uint64_t fault_pc = 0ULL;
#if defined(__x86_64__)
    if (uctx != NULL) {
        const ucontext_t *uc = (const ucontext_t *)uctx;
        fault_pc = (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
    }
#elif defined(__aarch64__)
    if (uctx != NULL) {
        const ucontext_t *uc = (const ucontext_t *)uctx;
        fault_pc = (uint64_t)uc->uc_mcontext.pc;
    }
#endif

    cg_write_crash_file_and_stop(cg_sig_name(sig), cg_sig_meaning(sig), fault_addr, fault_pc);
}

static void mpidbg_crash_guard_install_handlers(void) {
    struct rlimit zero_core;
    zero_core.rlim_cur = 0;
    zero_core.rlim_max = 0;
    (void)setrlimit(RLIMIT_CORE, &zero_core);

    stack_t ss;
    ss.ss_sp = g_altstack_mem;
    ss.ss_size = sizeof(g_altstack_mem);
    ss.ss_flags = 0;
    (void)sigaltstack(&ss, NULL);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = mpidbg_crash_guard_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;

    static const int fatal_sigs[] = { SIGSEGV, SIGFPE, SIGBUS, SIGILL, SIGABRT };
    for (size_t i = 0; i < sizeof(fatal_sigs) / sizeof(fatal_sigs[0]); i++) {
        (void)sigaction(fatal_sigs[i], &sa, NULL);
    }
}

/* Records a non-zero exit status (`exit(3)`, `return 3` from main) in `/tmp/mpidbg-exit-<pid>.info` so the
 * node daemon can report it: an unattached rank is a child of the launcher and its status cannot be read by us.
 * Registered first, hence run last, i.e. after the program's own atexit/on_exit handlers (`WI-042`). */
/* data[0] = load bias, data[1] = lowest mapped address (dladdr's dli_fbase) of the main program */
static int cg_first_obj_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz;
    uintptr_t *d = (uintptr_t *)data;
    uintptr_t lo = (uintptr_t)-1;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type == PT_LOAD && info->dlpi_phdr[i].p_vaddr < lo) lo = info->dlpi_phdr[i].p_vaddr;
    }
    d[0] = (uintptr_t)info->dlpi_addr;
    d[1] = (lo == (uintptr_t)-1) ? 0 : d[0] + lo;
    return 1;
}

static void cg_on_exit(int status, void *arg) {
    (void)arg;
    if (status == 0) {
        return;
    }
    char path[96];
    char *p = path;
    char *pend = path + sizeof(path) - 1;
    p = cg_append_str(p, pend, "/tmp/mpidbg-exit-");
    p = cg_append_u64_dec(p, pend, (uint64_t)syscall(SYS_getpid));
    p = cg_append_str(p, pend, ".info");
    *p = '\0';
    /* Where exit() was called from: the innermost frame inside the main executable. */
    uint64_t off = 0;
    char exe[256] = {0};
    {
        void *frames[24];
        int n = backtrace(frames, 24);
        uintptr_t obj[2] = {0, 0};
        dl_iterate_phdr(cg_first_obj_cb, obj);
        for (int i = 0; i < n && off == 0; i++) {
            Dl_info di;
            if (obj[1] != 0 && dladdr(frames[i], &di) && (uintptr_t)di.dli_fbase == obj[1]) {
                off = (uint64_t)((uintptr_t)frames[i] - obj[0]) - 1;
            }
        }
        ssize_t l = readlink("/proc/self/exe", exe, sizeof exe - 1);
        if (l > 0) exe[l] = 0;
    }
    char body[320];
    char *b = body;
    char *bend = body + sizeof(body) - 1;
    b = cg_append_u64_dec(b, bend, (uint64_t)(unsigned)status);
    b = cg_append_str(b, bend, "\n");
    b = cg_append_str(b, bend, exe);
    b = cg_append_str(b, bend, "\n");
    b = cg_append_u64_hex(b, bend, off);
    b = cg_append_str(b, bend, "\n");
    *b = '\0';
    int fd = cg_open_private(path);
    if (fd >= 0) {
        ssize_t _unused = write(fd, body, cg_strlen(body));
        (void)_unused;
        close(fd);
    }
}

__attribute__((constructor))
static void mpidbg_crash_guard_init(void) {
    (void)on_exit(cg_on_exit, NULL);
    /* Prevent UCX and Open MPI OPAL from hijacking fatal signals away from mpidbg. */
    setenv("UCX_ERROR_SIGNALS", "", 1);
    setenv("OMPI_MCA_opal_signal", "", 1);
    /* Line-buffer piped stdout so printf("...\n") without fflush() appears live while stepping. */
    const char *no_lbuf = getenv("MPIDBG_NO_LINEBUF");
    if ((!no_lbuf || no_lbuf[0] == '\0' || no_lbuf[0] == '0') && !isatty(STDOUT_FILENO)) {
        (void)setvbuf(stdout, NULL, _IOLBF, 0);
    }
    mpidbg_crash_guard_install_handlers();
}

/* `dlsym(RTLD_NEXT)` cannot see a libmpi that was dlopen'ed with RTLD_LOCAL (e.g. by mpi4py when
 * Python imports it): look the symbol up in every already-loaded libmpi object instead. */
static int cg_mpi_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz;
    void **slot = (void **)data; /* [0] = symbol name, [1] = result */
    if (slot[1] != NULL || info->dlpi_name == NULL || strstr(info->dlpi_name, "libmpi") == NULL ||
        strstr(info->dlpi_name, "libmpidbg") != NULL) {
        return 0;
    }
    void *h = dlopen(info->dlpi_name, RTLD_NOLOAD | RTLD_LAZY);
    if (h != NULL) {
        slot[1] = dlsym(h, (const char *)slot[0]);
    }
    return 0;
}

static void *cg_find_in_loaded_mpi(const char *name) {
    void *slot[2] = { (void *)name, NULL };
    dl_iterate_phdr(cg_mpi_cb, slot);
    return slot[1];
}

static void cg_stop_after_init(void);

/* Re-assert signal handlers right after MPI_Init / MPI_Init_thread in case a fabric provider touched them,
 * then (MPIDBG_STOP_AFTER_INIT=1) freeze the rank here so the user gets control after MPI start-up. */
int MPI_Init(int *argc, char ***argv) {
    typedef int (*mpi_init_fn_t)(int *, char ***);
    mpi_init_fn_t real_fn = (mpi_init_fn_t)dlsym(RTLD_NEXT, "MPI_Init");
    if (real_fn == NULL) {
        real_fn = (mpi_init_fn_t)dlsym(RTLD_DEFAULT, "PMPI_Init");
    }
    if (real_fn == NULL) {
        real_fn = (mpi_init_fn_t)cg_find_in_loaded_mpi("MPI_Init");
    }
    int rc = (real_fn != NULL) ? real_fn(argc, argv) : -1;
    mpidbg_crash_guard_install_handlers();
    if (rc == 0) cg_stop_after_init();
    return rc;
}

int MPI_Init_thread(int *argc, char ***argv, int required, int *provided) {
    typedef int (*mpi_init_thread_fn_t)(int *, char ***, int, int *);
    mpi_init_thread_fn_t real_fn = (mpi_init_thread_fn_t)dlsym(RTLD_NEXT, "MPI_Init_thread");
    if (real_fn == NULL) {
        real_fn = (mpi_init_thread_fn_t)dlsym(RTLD_DEFAULT, "PMPI_Init_thread");
    }
    if (real_fn == NULL) {
        real_fn = (mpi_init_thread_fn_t)cg_find_in_loaded_mpi("MPI_Init_thread");
    }
    int rc = (real_fn != NULL) ? real_fn(argc, argv, required, provided) : -1;
    mpidbg_crash_guard_install_handlers();
    if (rc == 0) cg_stop_after_init();
    return rc;
}

/* Hold ranks calling MPI_Abort before PRRTE/Slurm kills the entire parallel allocation. */
__attribute__((noinline))
int mpidbg_crash_guard_mpi_abort(void *comm_opaque, int errorcode) {
    (void)comm_opaque;
    uint64_t caller_pc = (uint64_t)(uintptr_t)__builtin_return_address(0);
    cg_write_crash_file_and_stop(
        "SIGABRT",
        "MPI_Abort intercepted before job teardown",
        (uint64_t)(uint32_t)errorcode,
        caller_pc
    );
    return errorcode;
}

int MPI_Abort(void *comm_opaque, int errorcode) {
    return mpidbg_crash_guard_mpi_abort(comm_opaque, errorcode);
}

/* ---- Stop right after MPI_Init (`mpidbg run`, default start-at mpi-init) ----------------------
 * With MPIDBG_STOP_AFTER_INIT=1 (set by the rank shim) each rank freezes itself with SIGSTOP as soon
 * as MPI_Init / MPI_Init_thread (C) or mpi_init_ / mpi_init_thread_ (Fortran) returns successfully,
 * after writing /tmp/mpidbg-init-<pid>. The node daemon sees the stopped, marked process and reports
 * it as stopped: no GDB is attached, so the (slow) MPI start-up runs at full speed, and the user
 * gets control at the first line after MPI_Init. These wrappers forward to the next definition
 * (the message-queue tracker's, or the MPI library's) with dlsym(RTLD_NEXT). */
static volatile int g_cg_init_stopped = 0;

static void cg_stop_after_init(void) {
    if (g_cg_init_stopped) return;
    g_cg_init_stopped = 1;
    const char *want = getenv("MPIDBG_STOP_AFTER_INIT");
    if (!want || want[0] != '1') return;
    pid_t pid = (pid_t)syscall(SYS_getpid);
    char path[96];
    char *p = path;
    char *pend = path + sizeof(path) - 1;
    p = cg_append_str(p, pend, "/tmp/mpidbg-init-");
    p = cg_append_u64_dec(p, pend, (uint64_t)pid);
    *p = '\0';
    int fd = cg_open_private(path);
    if (fd >= 0) close(fd);
    syscall(SYS_kill, pid, SIGSTOP);
}

/* Fortran programs initialise through mpi_init_, which never reaches the C wrappers above. */
void mpi_init_(int *ierr) {
    void (*next)(int *) = (void (*)(int *))dlsym(RTLD_NEXT, "mpi_init_");
    if (!next) next = (void (*)(int *))cg_find_in_loaded_mpi("mpi_init_");
    if (!next) return;
    next(ierr);
    /* BUG-021: libgfortran installs its own fatal-signal handlers when the Fortran main starts, before this call;
     * take them back as the C wrappers do, or an unattached rank never reaches crash_guard. */
    mpidbg_crash_guard_install_handlers();
    if (ierr && *ierr == 0) cg_stop_after_init();
}

void mpi_init_thread_(int *required, int *provided, int *ierr) {
    void (*next)(int *, int *, int *) = (void (*)(int *, int *, int *))dlsym(RTLD_NEXT, "mpi_init_thread_");
    if (!next) next = (void (*)(int *, int *, int *))cg_find_in_loaded_mpi("mpi_init_thread_");
    if (!next) return;
    next(required, provided, ierr);
    mpidbg_crash_guard_install_handlers();  /* BUG-021, see mpi_init_ */
    if (ierr && *ierr == 0) cg_stop_after_init();
}

/* `use mpi_f08` (Open MPI): the program calls mpi_init_f08_ / mpi_init_thread_f08_ in libmpi_usempif08, which reach
 * neither the wrappers above nor the C ones. libgfortran's handlers are in place here too (BUG-021), so take them back.
 * Only the handlers: the stop after init stays off for this path, where BUG-018 probes start-up instead. `ierror` is
 * optional in the f08 interface and arrives as NULL when absent. */
void mpi_init_f08_(int *ierr) {
    void (*next)(int *) = (void (*)(int *))dlsym(RTLD_NEXT, "mpi_init_f08_");
    if (!next) next = (void (*)(int *))cg_find_in_loaded_mpi("mpi_init_f08_");
    if (!next) return;
    next(ierr);
    mpidbg_crash_guard_install_handlers();
}

void mpi_init_thread_f08_(int *required, int *provided, int *ierr) {
    void (*next)(int *, int *, int *) = (void (*)(int *, int *, int *))dlsym(RTLD_NEXT, "mpi_init_thread_f08_");
    if (!next) next = (void (*)(int *, int *, int *))cg_find_in_loaded_mpi("mpi_init_thread_f08_");
    if (!next) return;
    next(required, provided, ierr);
    mpidbg_crash_guard_install_handlers();
}
