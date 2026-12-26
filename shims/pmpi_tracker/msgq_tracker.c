/*
 * mpidbg PMPI message-queue tracker (WI-011), loaded with `mpidbg run --msgq`.
 *
 * LD_PRELOAD interposer for the C point-to-point / completion / collective entry points. It
 * publishes, per process, a fixed-layout shared-memory table that the node daemon reads while the
 * rank runs or is stopped:
 *   - in-flight operations (pending sends, posted receives) with peer (world rank), tag, comm,
 *     size, and whether the rank is currently *waiting* on them (all-of / any-of semantics);
 *   - the MPI call the rank is blocked in;
 *   - per-channel counters of messages initiated (sender side) and received (receiver side),
 *     from which the coordinator derives unexpected messages.
 * It works with any MPI ABI because it is compiled against the job's own `mpi.h` at `run` time.
 *
 * Layout contract (little-endian, read by crates/mpidbg-daemon/src/msgq.rs):
 *   header 64 B | comms[MQT_MAX_COMMS] 64 B | ops[MQT_MAX_OPS] 64 B | sent/recvd[MQT_MAX_CHAN] 32 B
 *   | topo[MQT_MAX_COMMS] 64 B | wins[MQT_MAX_WINS] 64 B
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <link.h>
#include <mpi.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MQT_MAGIC 0x4d50444251554555ULL /* "MPDBQUEU" */
#define MQT_VERSION 8u
#define MQT_MAX_COMMS 64
#define MQT_MAX_OPS 512
#define MQT_MAX_CHAN 2048
#define MQT_MAX_WINS 32
#define MQT_MAX_DIMS 4

enum { K_FREE = 0, K_SEND = 1, K_RECV = 2 };
enum { W_NONE = 0, W_ALL = 1, W_ANY = 2 };
enum { M_STD = 0, M_SYNC = 1, M_BUF = 2, M_READY = 3, M_PROBE = 4 };

typedef struct {
    uint64_t comm_id;
    int32_t size;
    int32_t is_world;
    char name[48];
} mqt_comm; /* 64 B */

typedef struct {
    uint32_t kind, wait;
    int32_t peer, peer_local, tag, comm_slot;
    uint64_t bytes, req;
    uint32_t mode, blocking;
    uint64_t seq, pad;
} mqt_op; /* 64 B */

typedef struct {
    uint64_t comm_id;
    int32_t peer, tag;
    uint64_t count, bytes;
} mqt_chan; /* 32 B */

/* Per comm slot (same index as comms[]): this rank's place in the communicator and, for Cartesian
 * communicators, the grid it sits in (WI-017). ndims == 0: no Cartesian topology. */
typedef struct {
    int32_t local_rank, ndims;
    int32_t dims[MQT_MAX_DIMS], periods[MQT_MAX_DIMS], coords[MQT_MAX_DIMS];
    int32_t pad[2];
} mqt_topo; /* 64 B */

/* One live RMA window created by this rank. */
typedef struct {
    uint64_t base, size;
    int32_t comm_slot, disp_unit, live, pad;
    char name[32];
} mqt_win; /* 64 B */

/* Active collective call parameters and pre-abort MPI error trap record (WI-033). */
typedef struct {
    uint32_t active;
    int32_t comm_slot;
    int32_t root;
    int32_t dt_size;
    int64_t count;
    uint32_t coll_seq;
    int32_t err_code;
    char call[32];
    char err_msg[64];
} mqt_coll; /* 128 B */

/* One finished-or-active collective call, kept in a ring so that a mismatch between ranks can still be
 * found after the job has completed (WI-042). */
#define MQT_HIST 64
typedef struct {
    uint32_t used, seq;
    int32_t root, dt_size;
    uint64_t comm_id;
    int64_t count;
    uint64_t ret_off; /* call site: offset in the main executable (0: unknown, e.g. called from a library) */
    char call[32];
    char dt_name[32]; /* predefined MPI datatype name, empty for derived types */
    char op[24];      /* predefined reduction operation, empty when not applicable */
} mqt_hrec; /* 128 B */

typedef struct {
    uint32_t n; /* total calls recorded; record i lives in rec[i % MQT_HIST] */
    uint32_t pad;
    char exe[248]; /* path of the main executable, for turning ret_off into file:line (addr2line) */
    mqt_hrec rec[MQT_HIST];
} mqt_hist;

/* One point-to-point call (WI-042), kept in a ring so that a datatype mismatch between a send and the receive that
 * matched it can be found after the job: the k-th send from A to B with a tag matches the k-th receive at B from A. */
#define MQT_P2P 256
typedef struct {
    uint32_t used, is_send;
    int32_t peer, tag; /* rank in the communicator (-1: MPI_ANY_SOURCE), tag (-1: MPI_ANY_TAG) */
    uint64_t comm_id;
    int64_t count;
    uint64_t ret_off;
    char dt_name[24]; /* predefined MPI datatype name, empty for derived types */
} mqt_prec; /* 64 B */

typedef struct {
    uint32_t n, pad; /* total calls recorded; record i lives in rec[i % MQT_P2P] */
    mqt_prec rec[MQT_P2P];
} mqt_p2p;

/* Call chain of one collective call (WI-070): `addr[0]` is the call site (what `ret_off` of the history record holds),
 * `addr[1..]` its callers, all as offsets in the main executable (return address minus one), innermost first. Frames in
 * shared libraries are left out, so a collective issued from a library still names the user's code that called it.
 * Record i of the ring belongs to history record i. Needed because a helper such as global_sum() issues the collective
 * from one line, whichever of its callers reached it. */
#define MQT_CPATH_DEPTH 7
typedef struct {
    uint32_t used, depth;
    uint64_t addr[MQT_CPATH_DEPTH];
} mqt_cpath; /* 64 B */

typedef struct {
    uint32_t n, pad; /* equals hist.n */
    mqt_cpath rec[MQT_HIST];
} mqt_cpaths;

/* Per point-to-point call (WI-062; record i belongs to p2p record i): the epoch (collectives this rank had completed,
 * at the send, or at the completion of the receive) and, for a receive, the source and tag of the message it matched
 * (rank in the communicator; -1 unknown). Needed to find a message that a rank received in the round before the one
 * its sender posted it in. */
typedef struct {
    uint32_t epoch;
    int32_t src, tag, pad;
} mqt_pmeta; /* 16 B */

typedef struct {
    uint32_t n, pad; /* equals p2p.n */
    mqt_pmeta rec[MQT_P2P];
} mqt_pmetas;

typedef struct {
    uint64_t magic;
    uint32_t version;
    int32_t world_rank;
    int32_t world_size;
    uint32_t pid;
    volatile uint32_t seq; /* seqlock: odd while a writer is updating */
    uint32_t n_comms;
    char blocked_in[32];
    mqt_comm comms[MQT_MAX_COMMS];
    mqt_op ops[MQT_MAX_OPS];
    mqt_chan sent[MQT_MAX_CHAN];
    mqt_chan recvd[MQT_MAX_CHAN];
    mqt_topo topo[MQT_MAX_COMMS];
    mqt_win wins[MQT_MAX_WINS];
    mqt_coll coll;
    mqt_hist hist;
    mqt_p2p p2p;
    mqt_cpaths cpath;
    mqt_pmetas pmeta;
} mqt_shm;

_Static_assert(sizeof(mqt_comm) == 64, "comm layout");
_Static_assert(sizeof(mqt_op) == 64, "op layout");
_Static_assert(sizeof(mqt_chan) == 32, "chan layout");
_Static_assert(sizeof(mqt_topo) == 64, "topo layout");
_Static_assert(sizeof(mqt_win) == 64, "win layout");
_Static_assert(sizeof(mqt_coll) == 128, "coll layout");
_Static_assert(sizeof(mqt_hrec) == 128, "hist record layout");
_Static_assert(sizeof(mqt_prec) == 64, "p2p record layout");
_Static_assert(sizeof(mqt_cpath) == 64, "call path record layout");
_Static_assert(sizeof(mqt_pmeta) == 16, "p2p meta record layout");
_Static_assert(offsetof(mqt_shm, comms) == 64, "header layout");

static mqt_shm *g_shm;
/* Exported so mpidbg-coord can inspect the compiled MPI_Fint width before launch (WI-099). */
const uint32_t mpidbg_msgq_fint_size = (uint32_t)sizeof(MPI_Fint);
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
/* Thread-local re-entrancy guard (WI-092): prevents double-counting when Fortran PMPI wrappers
 * delegate to C `MPI_*` (or vice versa) on some MPI implementations. */
static __thread int g_in_wrap = 0;
static int g_keyval = MPI_KEYVAL_INVALID;
static MPI_Errhandler g_errh = MPI_ERRHANDLER_NULL;
static uint64_t g_seq;
static uint32_t g_coll_seq[MQT_MAX_COMMS];
/* Collectives this rank has completed (a blocking one when it returns, a nonblocking one when a Test/Wait observes it):
 * the "epoch" of WI-062. Changed and read under g_lock. */
static uint32_t g_epoch;
/* Request handles of nonblocking collectives still to complete (0: free slot). */
#define MQT_NBC 64
static uint64_t g_nbc[MQT_NBC];
/* Persistent point-to-point request templates (WI-099): populated by MPI_*_init, activated by MPI_Start/Startall. */
#define MQT_MAX_PERSIST 1024
typedef struct {
    uint64_t req;
    int kind, mode, peer_local, tag, count;
    MPI_Comm comm;
    MPI_Datatype dt;
    void *ra;
    int used;
} mqt_persist;
static mqt_persist g_persist[MQT_MAX_PERSIST];
/* world rank of each local rank, per comm slot (remote group for intercommunicators) */
static int *g_world_of[MQT_MAX_COMMS];
/* group hash of each slot (several communicator objects may share one group) */
static uint64_t g_base_id[MQT_MAX_COMMS];
static uint64_t g_win_handle[MQT_MAX_WINS];

static void w_begin(void) {
    pthread_mutex_lock(&g_lock);
    __atomic_add_fetch(&g_shm->seq, 1, __ATOMIC_ACQ_REL);
}
static void w_end(void) {
    __atomic_add_fetch(&g_shm->seq, 1, __ATOMIC_ACQ_REL);
    pthread_mutex_unlock(&g_lock);
}

/* MPIDBG_JITTER_US=<n>: a random pause of up to n microseconds at every point-to-point call, collective and completion,
 * to shake out message-ordering races (`mpidbg --jitter`, WI-062). */
static void jitter(void) {
    static long max_us = -1;
    static uint64_t state;
    if (max_us < 0) {
        const char *e = getenv("MPIDBG_JITTER_US");
        max_us = e ? atol(e) : 0;
        state = ((uint64_t)getpid() * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)time(NULL) ^ 0x2545f4914f6cdd1dULL;
    }
    if (max_us <= 0) return;
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    usleep((useconds_t)(state % (uint64_t)(max_us + 1)));
}

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int slot_delete(MPI_Comm c, int k, void *v, void *x) {
    (void)c; (void)k; (void)v; (void)x;
    return MPI_SUCCESS;
}

/* Comm slot for `comm` (created on first use; -1 if the table is full or uninitialised). */
static int comm_slot_ex(MPI_Comm comm, int fresh);
static int comm_slot(MPI_Comm comm) { return comm_slot_ex(comm, 0); }

/* `fresh`: the communicator was just created by a wrapper, so it is a distinct object even when an
 * earlier communicator spans the same group (dups, reordered Cartesian communicators). Because
 * `g_keyval` uses `MPI_COMM_NULL_COPY_FN`, a genuinely new communicator never inherits the attribute
 * from its parent; if `found` is true, this exact handle was already registered (WI-099). */
static int comm_slot_ex(MPI_Comm comm, int fresh) {
    if (!g_shm || comm == MPI_COMM_NULL) return -1;
    void *val = NULL;
    int found = 0;
    if (g_keyval != MPI_KEYVAL_INVALID) {
        PMPI_Comm_get_attr(comm, g_keyval, &val, &found);
        if (found) return (int)(intptr_t)val - 1;
    }
    int inter = 0, size = 0;
    MPI_Group g, wg;
    PMPI_Comm_test_inter(comm, &inter);
    if (inter) {
        PMPI_Comm_remote_size(comm, &size);
        PMPI_Comm_remote_group(comm, &g);
    } else {
        PMPI_Comm_size(comm, &size);
        PMPI_Comm_group(comm, &g);
    }
    PMPI_Comm_group(MPI_COMM_WORLD, &wg);
    int *local = malloc(sizeof(int) * (size_t)(size > 0 ? size : 1));
    int *world = malloc(sizeof(int) * (size_t)(size > 0 ? size : 1));
    for (int i = 0; i < size; i++) local[i] = i;
    PMPI_Group_translate_ranks(g, size, local, wg, world);
    PMPI_Group_free(&g);
    PMPI_Group_free(&wg);
    free(local);
    uint64_t base = fnv(1469598103934665603ULL, &size, sizeof size);
    base = fnv(base, world, sizeof(int) * (size_t)size) | 1ULL;
    uint64_t id = base;
    int is_world = 0;
    PMPI_Comm_compare(comm, MPI_COMM_WORLD, &is_world);
    is_world = (is_world == MPI_IDENT);

    w_begin();
    int slot = -1;
    if (fresh) {
        /* the k-th communicator over this group gets a distinct id; creation is collective, so
         * every member numbers them the same way */
        uint32_t k = 0;
        for (uint32_t i = 0; i < g_shm->n_comms; i++) if (g_base_id[i] == base) k++;
        if (k) id = fnv(base, &k, sizeof k) | 1ULL;
    } else {
        for (uint32_t i = 0; i < g_shm->n_comms; i++) {
            if (g_base_id[i] == base) { slot = (int)i; break; }
        }
        if (slot >= 0) id = g_shm->comms[slot].comm_id;
    }
    if (slot < 0 && g_shm->n_comms < MQT_MAX_COMMS) {
        slot = (int)g_shm->n_comms;
        mqt_comm *c = &g_shm->comms[slot];
        c->comm_id = id;
        g_base_id[slot] = base;
        PMPI_Comm_rank(comm, &g_shm->topo[slot].local_rank);
        c->size = size;
        c->is_world = is_world;
        char name[MPI_MAX_OBJECT_NAME] = {0};
        int len = 0;
        PMPI_Comm_get_name(comm, name, &len);
        if (is_world) snprintf(c->name, sizeof c->name, "MPI_COMM_WORLD");
        else if (len > 0) snprintf(c->name, sizeof c->name, "%s", name);
        else snprintf(c->name, sizeof c->name, "comm#%04llx", (unsigned long long)(id & 0xffff));
        g_world_of[slot] = world;
        world = NULL;
        g_shm->n_comms++;
    }
    w_end();
    free(world);
    if (slot >= 0 && g_keyval != MPI_KEYVAL_INVALID)
        PMPI_Comm_set_attr(comm, g_keyval, (void *)(intptr_t)(slot + 1));
    return slot;
}

static int to_world(int slot, int local) {
    if (local < 0) return -1;
    if (slot < 0 || !g_world_of[slot] || local >= g_shm->comms[slot].size) return -1;
    int w = g_world_of[slot][local];
    return w == MPI_UNDEFINED ? -1 : w;
}

static uint64_t req_bits(const MPI_Request *r) {
    uint64_t v = 0;
    memcpy(&v, r, sizeof(MPI_Request) < sizeof v ? sizeof(MPI_Request) : sizeof v);
    return v;
}

static int32_t dt_bytes(MPI_Datatype t) {
    int sz = 0;
    if (t == MPI_DATATYPE_NULL || PMPI_Type_size(t, &sz) != MPI_SUCCESS) return -1;
    return (int32_t)(sz > 0 ? sz : 0);
}

static uint64_t nbytes(int count, MPI_Datatype t) {
    int32_t sz = dt_bytes(t);
    if (sz <= 0 || count < 0) return 0;
    return (uint64_t)count * (uint64_t)sz;
}

static void op_name(MPI_Op op, char *out, size_t n) {
    const char *s = "";
    if (op == MPI_OP_NULL) s = "";
    else if (op == MPI_SUM) s = "MPI_SUM";
    else if (op == MPI_MAX) s = "MPI_MAX";
    else if (op == MPI_MIN) s = "MPI_MIN";
    else if (op == MPI_PROD) s = "MPI_PROD";
    else if (op == MPI_LAND) s = "MPI_LAND";
    else if (op == MPI_LOR) s = "MPI_LOR";
    else if (op == MPI_LXOR) s = "MPI_LXOR";
    else if (op == MPI_BAND) s = "MPI_BAND";
    else if (op == MPI_BOR) s = "MPI_BOR";
    else if (op == MPI_BXOR) s = "MPI_BXOR";
    else if (op == MPI_MAXLOC) s = "MPI_MAXLOC";
    else if (op == MPI_MINLOC) s = "MPI_MINLOC";
    else s = "user-op";
    snprintf(out, n, "%s", s);
}

static uintptr_t g_exe_bias; /* load bias: 0 for a non-PIE executable */
static uintptr_t g_exe_lo;   /* lowest mapped address of the executable */
static uintptr_t g_exe_hi;   /* one past its highest mapped address */

static int exe_base_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz; (void)data;
    /* the first object is the main program */
    g_exe_bias = (uintptr_t)info->dlpi_addr;
    uintptr_t lo = (uintptr_t)-1, hi = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        if (info->dlpi_phdr[i].p_vaddr < lo) lo = info->dlpi_phdr[i].p_vaddr;
        uintptr_t end = info->dlpi_phdr[i].p_vaddr + info->dlpi_phdr[i].p_memsz;
        if (end > hi) hi = end;
    }
    g_exe_lo = (lo == (uintptr_t)-1) ? 0 : g_exe_bias + lo;
    g_exe_hi = (lo == (uintptr_t)-1) ? 0 : g_exe_bias + hi;
    return 1;
}

/* Offset (minus one, so that line lookup lands on the call, not the next statement) of a return address in
 * the main executable, or 0 when it lies elsewhere. */
static uint64_t exe_offset(void *ra) {
    /* A range test, not dladdr(): dladdr scans the symbol table of the library that holds the address, which for a
     * large library (PETSc, MKL) costs tens of microseconds per frame and per collective. */
    uintptr_t a = (uintptr_t)ra;
    if (!ra || g_exe_lo == 0 || a < g_exe_lo || a >= g_exe_hi) return 0;
    return (uint64_t)(a - g_exe_bias) - 1; /* the ELF virtual address addr2line expects */
}

/* The user-code call chain of a collective (WI-070), innermost first, as executable offsets (see mqt_cpath).
 * MPIDBG_COLL_PATH=<n> limits the depth (1: the call site only, no stack walk; default and maximum 7). */
static int call_path(void *ra, uint64_t *out, int max) {
    static int depth = -1;
    if (depth < 0) {
        const char *e = getenv("MPIDBG_COLL_PATH");
        depth = e ? atoi(e) : MQT_CPATH_DEPTH;
        if (depth < 1) depth = 1;
        if (depth > MQT_CPATH_DEPTH) depth = MQT_CPATH_DEPTH;
    }
    if (max > depth) max = depth;
    int n = 0;
    uint64_t site = exe_offset(ra);
    if (max <= 1 || g_exe_lo == 0) {
        if (site) out[n++] = site;
        return n;
    }
    void *fr[24];
    int nf = backtrace(fr, 24);
    /* A stack that unwound to its end finishes in the executable's _start, whose "return address" maps to the last
     * line of main: not a call site. */
    if (nf > 0 && nf < 24 && exe_offset(fr[nf - 1])) nf--;
    int i = 0;
    while (i < nf && fr[i] != ra) i++;
    if (i == nf) { /* the unwinder lost the wrapper's frame: fall back to the call site */
        if (site) out[n++] = site;
        return n;
    }
    for (; i < nf && n < max; i++) {
        uint64_t o = fr[i] == ra ? site : exe_offset(fr[i]);
        if (o) out[n++] = o;
    }
    return n;
}

static void coll_begin(const char *call, MPI_Comm comm, int root, MPI_Datatype dt, int64_t count,
                       MPI_Op op, void *ra) {
    if (!g_shm) return;
    jitter();
    int slot = comm_slot(comm);
    int32_t dtsz = dt_bytes(dt);
    /* MPI_Type_get_name needs MPI_MAX_OBJECT_NAME bytes: Open MPI 4.x pads the name with NULs to that length. */
    char dtn[MPI_MAX_OBJECT_NAME + 1] = {0}, opn[32] = {0};
    int len = 0;
    if (dt != MPI_DATATYPE_NULL) {
        if (PMPI_Type_get_name(dt, dtn, &len) != MPI_SUCCESS) dtn[0] = 0;
        dtn[31] = 0;
        /* only predefined types are comparable between ranks: their name starts with "MPI_" */
        if (strncmp(dtn, "MPI_", 4) != 0) dtn[0] = 0;
    }
    op_name(op, opn, sizeof opn);
    uint64_t path[MQT_CPATH_DEPTH] = {0};
    int npath = call_path(ra, path, MQT_CPATH_DEPTH);
    w_begin();
    snprintf(g_shm->blocked_in, sizeof g_shm->blocked_in, "%s", call ? call : "");
    g_shm->coll.active = 1;
    g_shm->coll.comm_slot = slot;
    g_shm->coll.root = root;
    g_shm->coll.dt_size = dtsz;
    g_shm->coll.count = count;
    g_shm->coll.coll_seq = ++g_coll_seq[(slot >= 0 && slot < MQT_MAX_COMMS) ? slot : 0];
    snprintf(g_shm->coll.call, sizeof g_shm->coll.call, "%s", call ? call : "");
    {
        mqt_hrec *h = &g_shm->hist.rec[g_shm->hist.n % MQT_HIST];
        memset(h, 0, sizeof *h);
        h->seq = g_shm->coll.coll_seq;
        h->root = root;
        h->dt_size = dtsz;
        h->comm_id = (slot >= 0 && slot < MQT_MAX_COMMS) ? g_shm->comms[slot].comm_id : 0;
        h->count = count;
        h->ret_off = npath > 0 ? path[0] : 0;
        {
            mqt_cpath *cp = &g_shm->cpath.rec[g_shm->hist.n % MQT_HIST];
            memset(cp, 0, sizeof *cp);
            cp->depth = (uint32_t)npath;
            for (int k = 0; k < npath; k++) cp->addr[k] = path[k];
            cp->used = 1;
            g_shm->cpath.n = g_shm->hist.n + 1;
        }
        snprintf(h->call, sizeof h->call, "%s", call ? call : "");
        snprintf(h->dt_name, sizeof h->dt_name, "%s", dtn);
        snprintf(h->op, sizeof h->op, "%s", opn);
        h->used = 1;
        g_shm->hist.n++;
    }
    w_end();
}

static void coll_end(void) {
    if (!g_shm) return;
    w_begin();
    g_shm->coll.active = 0;
    g_shm->blocked_in[0] = 0;
    g_epoch++;
    w_end();
}

/* The communicator a file was opened on is not exposed by MPI-IO; only its group is. A collective MPI-IO call
 * is recorded on MPI_COMM_WORLD only when the file's group is MPI_COMM_WORLD's (same members, same order).
 * Recording a file opened on MPI_COMM_SELF or an I/O sub-communicator there advanced world's collective
 * sequence on some ranks only, and the digest reported a correct program as having skipped a collective
 * (PR 17 review). Returns MPI_COMM_NULL when the call should not be recorded. */
static MPI_Comm file_coll_comm(MPI_File fh) {
    MPI_Group fg = MPI_GROUP_NULL, wg = MPI_GROUP_NULL;
    int res = MPI_UNEQUAL;
    if (fh == MPI_FILE_NULL || PMPI_File_get_group(fh, &fg) != MPI_SUCCESS) return MPI_COMM_NULL;
    if (PMPI_Comm_group(MPI_COMM_WORLD, &wg) == MPI_SUCCESS) (void)PMPI_Group_compare(fg, wg, &res);
    if (fg != MPI_GROUP_NULL) (void)PMPI_Group_free(&fg);
    if (wg != MPI_GROUP_NULL) (void)PMPI_Group_free(&wg);
    return res == MPI_IDENT ? MPI_COMM_WORLD : MPI_COMM_NULL;
}

/* Synchronous MPI error handler (WI-033): invoked on the failing rank's exact call stack before
 * Open MPI / MPICH prints abort banners or unwinds frames. */
static void mqt_errhandler_fn(MPI_Comm *comm, int *errcode, ...) {
    (void)comm;
    int code = errcode ? *errcode : MPI_ERR_UNKNOWN;
    char err_str[MPI_MAX_ERROR_STRING] = {0};
    int len = 0;
    PMPI_Error_string(code, err_str, &len);
    const char *where = (g_shm && g_shm->blocked_in[0]) ? g_shm->blocked_in : "MPI call";
    int rank = g_shm ? g_shm->world_rank : -1;
    if (g_shm) {
        w_begin();
        g_shm->coll.err_code = code;
        snprintf(g_shm->coll.err_msg, sizeof g_shm->coll.err_msg, "%s in %s",
                 len > 0 ? err_str : "MPI error", where);
        w_end();
    }
    fprintf(stderr, "[mpidbg] MPI error on rank %d in %s: %s (code %d) — trapping at call site\n",
            rank, where, len > 0 ? err_str : "unknown error", code);
    fflush(stderr);
    raise(SIGABRT);
}

/* caller holds the writer lock */
static void chan_add(mqt_chan *tab, uint64_t comm_id, int peer, int tag, uint64_t bytes) {
    if (peer < 0) return;
    uint64_t h = fnv(fnv(comm_id, &peer, sizeof peer), &tag, sizeof tag);
    for (uint32_t i = 0; i < MQT_MAX_CHAN; i++) {
        mqt_chan *c = &tab[(h + i) % MQT_MAX_CHAN];
        if (c->count == 0 && c->comm_id == 0) {
            c->comm_id = comm_id;
            c->peer = peer;
            c->tag = tag;
        }
        if (c->comm_id == comm_id && c->peer == peer && c->tag == tag) {
            c->count++;
            c->bytes += bytes;
            return;
        }
    }
}

static void set_blocked(const char *call) {
    if (!g_shm) return;
    w_begin();
    snprintf(g_shm->blocked_in, sizeof g_shm->blocked_in, "%s", call ? call : "");
    w_end();
}

/* ---------------------------------------------------------------- argument checks (WI-042)
 * Some invalid arguments are accepted silently by the MPI library (a send with tag MPI_TAG_UB+1 just
 * hangs, a negative RMA target rank is ignored). Checked at the call, they are trapped on the failing
 * rank's exact stack like a library error. MPIDBG_NO_ARGCHECK=1 disables them. */
static int argcheck_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("MPIDBG_NO_ARGCHECK") ? 0 : 1;
    return v;
}

__attribute__((format(printf, 2, 3)))
static void arg_fault(const char *call, const char *fmt, ...) {
    char msg[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    if (g_shm) {
        w_begin();
        g_shm->coll.err_code = MPI_ERR_ARG;
        snprintf(g_shm->coll.err_msg, sizeof g_shm->coll.err_msg, "%.39s in %.20s", msg, call);
        w_end();
    }
    fprintf(stderr, "[mpidbg] invalid argument on rank %d in %s: %s — trapping at call site\n",
            g_shm ? g_shm->world_rank : -1, call, msg);
    fflush(stderr);
    raise(SIGABRT);
}

static int comm_peers(MPI_Comm comm) {
    int inter = 0, n = 0;
    if (PMPI_Comm_test_inter(comm, &inter) != MPI_SUCCESS) return -1;
    if (inter) return PMPI_Comm_remote_size(comm, &n) == MPI_SUCCESS ? n : -1;
    return PMPI_Comm_size(comm, &n) == MPI_SUCCESS ? n : -1;
}

/* rank: peer rank of a point-to-point call or an RMA target; any_ok: MPI_ANY_SOURCE allowed */
static void check_rank(const char *call, int rank, MPI_Comm comm, int any_ok) {
    if (!argcheck_on() || rank == MPI_PROC_NULL || (any_ok && rank == MPI_ANY_SOURCE)) return;
    int n = comm_peers(comm);
    if (n >= 0 && (rank < 0 || rank >= n)) arg_fault(call, "invalid rank %ld (communicator size %ld)", (long)rank, (long)n);
}

static void check_tag(const char *call, int tag, int any_ok) {
    if (!argcheck_on() || (any_ok && tag == MPI_ANY_TAG)) return;
    int *ub = NULL, flag = 0;
    long max = 32767; /* the minimum the standard guarantees */
    if (PMPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &flag) == MPI_SUCCESS && flag && ub) max = *ub;
    if (tag < 0 || tag > max) arg_fault(call, "invalid tag %ld (MPI_TAG_UB %ld)", (long)tag, max);
}

static void check_dtype(const char *call, MPI_Datatype dt) {
    if (argcheck_on() && dt == MPI_DATATYPE_NULL) arg_fault(call, "datatype is MPI_DATATYPE_NULL");
}

/* Adds an in-flight op; returns its index or -1. Counts sends at initiation. */
static int op_add_ra(int kind, int mode, int peer_local, int tag, MPI_Comm comm, int count,
                     MPI_Datatype dt, int blocking, uint32_t wait, void *ra) {
    uint64_t bytes = nbytes(count, dt);
    if (!g_shm || peer_local == MPI_PROC_NULL) return -1;
    jitter();
    {
        const char *call = g_shm->blocked_in[0] ? g_shm->blocked_in : (kind == K_SEND ? "MPI_Isend" : "MPI_Irecv");
        check_rank(call, peer_local, comm, kind == K_RECV);
        check_tag(call, tag, kind == K_RECV);
    }
    int slot = comm_slot(comm);
    int peer = peer_local == MPI_ANY_SOURCE ? -1 : to_world(slot, peer_local);
    uint64_t ppos = UINT64_MAX; /* position of this call in the p2p ring, for op_done */
    w_begin();
    if (mode != M_PROBE && slot >= 0 && slot < MQT_MAX_COMMS) {
        mqt_prec *h = &g_shm->p2p.rec[g_shm->p2p.n % MQT_P2P];
        char dtn[MPI_MAX_OBJECT_NAME + 1] = {0}; /* the size MPI_Type_get_name requires (see coll_begin) */
        int len = 0;
        if (dt != MPI_DATATYPE_NULL && PMPI_Type_get_name(dt, dtn, &len) == MPI_SUCCESS && strncmp(dtn, "MPI_", 4) == 0)
            dtn[sizeof h->dt_name - 1] = 0;
        else
            dtn[0] = 0;
        memset(h, 0, sizeof *h);
        h->is_send = kind == K_SEND;
        h->peer = peer_local == MPI_ANY_SOURCE ? -1 : peer_local;
        h->tag = tag == MPI_ANY_TAG ? -1 : tag;
        h->comm_id = g_shm->comms[slot].comm_id;
        h->count = count;
        h->ret_off = exe_offset(ra);
        snprintf(h->dt_name, sizeof h->dt_name, "%s", dtn);
        h->used = 1;
        ppos = g_shm->p2p.n;
        {
            mqt_pmeta *pm = &g_shm->pmeta.rec[ppos % MQT_P2P];
            pm->epoch = g_epoch;
            pm->src = -1;
            pm->tag = -1;
            pm->pad = 0;
        }
        g_shm->p2p.n++;
        g_shm->pmeta.n = g_shm->p2p.n;
    }
    int idx = -1;
    for (int i = 0; i < MQT_MAX_OPS; i++) {
        if (g_shm->ops[i].kind == K_FREE) { idx = i; break; }
    }
    if (idx >= 0) {
        mqt_op *o = &g_shm->ops[idx];
        o->kind = (uint32_t)kind;
        o->wait = wait;
        o->peer = peer;
        o->peer_local = peer_local == MPI_ANY_SOURCE ? -1 : peer_local;
        o->tag = tag == MPI_ANY_TAG ? -1 : tag;
        o->comm_slot = slot;
        o->bytes = bytes;
        o->req = 0;
        o->mode = (uint32_t)mode;
        o->blocking = (uint32_t)blocking;
        o->seq = ++g_seq;
        o->pad = ppos;
    }
    if (kind == K_SEND && mode != M_PROBE && slot >= 0)
        chan_add(g_shm->sent, g_shm->comms[slot].comm_id, peer, tag, bytes);
    w_end();
    return idx;
}

#define op_add(...) op_add_ra(__VA_ARGS__, __builtin_return_address(0))

static void op_set_req(int idx, const MPI_Request *r) {
    if (idx < 0 || !g_shm) return;
    w_begin();
    g_shm->ops[idx].req = req_bits(r);
    w_end();
}

/* Records the completion of op `idx` (receive counters from `st`) and frees its slot. */
static void op_done(int idx, const MPI_Status *st) {
    if (idx < 0 || !g_shm) return;
    w_begin();
    mqt_op *o = &g_shm->ops[idx];
    if (o->kind == K_RECV && o->mode != M_PROBE && st && o->comm_slot >= 0) {
        int cnt = 0;
        PMPI_Get_count(st, MPI_BYTE, &cnt);
        int src = to_world(o->comm_slot, st->MPI_SOURCE);
        chan_add(g_shm->recvd, g_shm->comms[o->comm_slot].comm_id, src, st->MPI_TAG,
                 cnt == MPI_UNDEFINED ? 0 : (uint64_t)cnt);
    }
    /* the receive's record in the p2p ring (if it is still there) gets the epoch at completion and what it matched */
    if (o->kind == K_RECV && o->mode != M_PROBE && o->pad != UINT64_MAX && g_shm->p2p.n - o->pad <= MQT_P2P) {
        mqt_pmeta *pm = &g_shm->pmeta.rec[o->pad % MQT_P2P];
        pm->epoch = g_epoch;
        if (st) {
            pm->src = st->MPI_SOURCE;
            pm->tag = st->MPI_TAG;
        }
    }
    memset(o, 0, sizeof *o);
    w_end();
}

static int op_find_req(uint64_t bits) {
    if (!g_shm || bits == 0) return -1;
    for (int i = 0; i < MQT_MAX_OPS; i++) {
        if (g_shm->ops[i].kind != K_FREE && g_shm->ops[i].req == bits) return i;
    }
    return -1;
}

static void mark_wait(const MPI_Request *reqs, int n, uint32_t wait) {
    if (!g_shm) return;
    w_begin();
    for (int i = 0; i < n; i++) {
        int idx = op_find_req(req_bits(&reqs[i]));
        if (idx >= 0) g_shm->ops[idx].wait = wait;
    }
    w_end();
}

/* ---------------------------------------------------------------- init / finalize */

static void tracker_init(void) {
    const char *prefix = getenv("MPIDBG_MSGQ_SHM");
    if (!prefix || g_shm) return;
    char path[512];
    snprintf(path, sizeof path, "%s%d", prefix, (int)getpid());
    /* /dev/shm is world-writable: do not follow a symlink, and do not trust a file someone else pre-created
     * (the ftruncate and memset below replace O_TRUNC, which would act on it before the owner is checked). */
    int fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    struct stat st_shm;
    if (fstat(fd, &st_shm) != 0 || !S_ISREG(st_shm.st_mode) || st_shm.st_uid != geteuid()) { close(fd); return; }
    if (ftruncate(fd, (off_t)sizeof(mqt_shm)) != 0) { close(fd); return; }
    void *p = mmap(NULL, sizeof(mqt_shm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return;
    mqt_shm *s = (mqt_shm *)p;
    memset(s, 0, sizeof *s);
    PMPI_Comm_rank(MPI_COMM_WORLD, &s->world_rank);
    PMPI_Comm_size(MPI_COMM_WORLD, &s->world_size);
    s->pid = (uint32_t)getpid();
    s->version = MQT_VERSION;
    dl_iterate_phdr(exe_base_cb, NULL);
    {
        ssize_t n = readlink("/proc/self/exe", s->hist.exe, sizeof s->hist.exe - 1);
        if (n > 0) s->hist.exe[n] = 0;
    }
    g_shm = s;
    PMPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, slot_delete, &g_keyval, NULL);
    if (!getenv("MPIDBG_NO_ERRTRAP")) {
        if (PMPI_Comm_create_errhandler(mqt_errhandler_fn, &g_errh) == MPI_SUCCESS) {
            PMPI_Comm_set_errhandler(MPI_COMM_WORLD, g_errh);
            PMPI_Comm_set_errhandler(MPI_COMM_SELF, g_errh);
        }
    }
    comm_slot(MPI_COMM_WORLD);
    __atomic_store_n(&s->magic, MQT_MAGIC, __ATOMIC_RELEASE);
}

/* Runtime consistency check (WI-099): the MPI library linked at run time must agree with the mpi.h this
 * tracker was compiled against on the size of a Fortran INTEGER, or every Fortran wrapper would read its
 * arguments with the wrong width. It cannot tell how the user's program was compiled: an executable built
 * with -fdefault-integer-8 against a 4-byte MPI is refused before launch by the DWARF check
 * (`check_fortran_int8_abi`), not here. */
static void f_check_int_abi(void) {
    static int checked = 0;
    if (checked) return;
    checked = 1;
    int fint_sz = 0;
    if (PMPI_Type_size(MPI_INTEGER, &fint_sz) == MPI_SUCCESS && fint_sz > 0 &&
        (size_t)fint_sz != sizeof(MPI_Fint)) {
        fprintf(stderr,
                "mpidbg: Fortran default INTEGER size is %d bytes (MPI_INTEGER), but the PMPI "
                "tracker was compiled with %zu-byte MPI_Fint. Rebuild with matching MPI_Fint or "
                "run without --msgq.\n",
                fint_sz, sizeof(MPI_Fint));
        fflush(stderr);
        abort();
    }
}

int MPI_Init(int *argc, char ***argv) {
    if (g_in_wrap > 0) return PMPI_Init(argc, argv);
    g_in_wrap++;
    int rc = PMPI_Init(argc, argv);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) tracker_init();
    return rc;
}

int MPI_Init_thread(int *argc, char ***argv, int req, int *prov) {
    if (g_in_wrap > 0) return PMPI_Init_thread(argc, argv, req, prov);
    g_in_wrap++;
    int rc = PMPI_Init_thread(argc, argv, req, prov);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) tracker_init();
    return rc;
}

int MPI_Finalize(void) {
    if (g_in_wrap > 0) return PMPI_Finalize();
    set_blocked("MPI_Finalize");
    g_in_wrap++;
    int rc = PMPI_Finalize();
    g_in_wrap--;
    return rc;
}

/* ---------------------------------------------------------------- communicators, topologies, RMA (WI-017) */

/* Registers a communicator a wrapper just created. */
static int track_new_comm(MPI_Comm c) {
    if (!g_shm || c == MPI_COMM_NULL) return -1;
    if (g_errh != MPI_ERRHANDLER_NULL) PMPI_Comm_set_errhandler(c, g_errh);
    return comm_slot_ex(c, 1);
}

static void record_cart(int slot, MPI_Comm c) {
    int nd = 0;
    if (slot < 0 || PMPI_Cartdim_get(c, &nd) != MPI_SUCCESS || nd <= 0 || nd > MQT_MAX_DIMS) return;
    int dims[MQT_MAX_DIMS], per[MQT_MAX_DIMS], co[MQT_MAX_DIMS];
    if (PMPI_Cart_get(c, nd, dims, per, co) != MPI_SUCCESS) return;
    w_begin();
    mqt_topo *t = &g_shm->topo[slot];
    t->ndims = nd;
    for (int i = 0; i < nd; i++) { t->dims[i] = dims[i]; t->periods[i] = per[i]; t->coords[i] = co[i]; }
    w_end();
}

/* BUG-017: an application that installs MPI_ERRORS_ARE_FATAL (miniAMR, many codes) replaces the trap's handler on
 * that communicator, so a failure aborts the job inside the library with no stack for the digest. Both handlers
 * end the whole job, so where the application asks for the fatal one keep ours. Anything else (MPI_ERRORS_RETURN,
 * the application's own handler) is behaviour the application relies on and is passed through unchanged. */
int MPI_Comm_set_errhandler(MPI_Comm c, MPI_Errhandler eh) {
    if (g_in_wrap > 0) return PMPI_Comm_set_errhandler(c, eh);
    if (g_errh != MPI_ERRHANDLER_NULL && eh == MPI_ERRORS_ARE_FATAL) eh = g_errh;
    g_in_wrap++;
    int rc = PMPI_Comm_set_errhandler(c, eh);
    g_in_wrap--;
    return rc;
}

#define NEWCOMM(NAME, PARAMS, ARGS, OUT, CART)                  \
    int NAME PARAMS {                                           \
        if (g_in_wrap > 0) return P##NAME ARGS;                 \
        g_in_wrap++;                                            \
        int rc = P##NAME ARGS;                                  \
        g_in_wrap--;                                            \
        if (rc == MPI_SUCCESS) {                                \
            int slot = track_new_comm(*(OUT));                  \
            if (CART) record_cart(slot, *(OUT));                \
        }                                                       \
        return rc;                                              \
    }

NEWCOMM(MPI_Comm_dup, (MPI_Comm c, MPI_Comm *n), (c, n), n, 0)
NEWCOMM(MPI_Comm_split, (MPI_Comm c, int color, int key, MPI_Comm *n), (c, color, key, n), n, 0)
NEWCOMM(MPI_Comm_split_type, (MPI_Comm c, int type, int key, MPI_Info info, MPI_Comm *n),
        (c, type, key, info, n), n, 0)
NEWCOMM(MPI_Comm_create, (MPI_Comm c, MPI_Group g, MPI_Comm *n), (c, g, n), n, 0)
NEWCOMM(MPI_Comm_create_group, (MPI_Comm c, MPI_Group g, int tag, MPI_Comm *n), (c, g, tag, n), n, 0)
NEWCOMM(MPI_Cart_create,
        (MPI_Comm c, int nd, const int dims[], const int per[], int reorder, MPI_Comm *n),
        (c, nd, dims, per, reorder, n), n, 1)
NEWCOMM(MPI_Cart_sub, (MPI_Comm c, const int remain[], MPI_Comm *n), (c, remain, n), n, 1)

int MPI_Comm_set_name(MPI_Comm c, const char *name) {
    if (g_in_wrap > 0) return PMPI_Comm_set_name(c, name);
    g_in_wrap++;
    int rc = PMPI_Comm_set_name(c, name);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && g_shm && name) {
        int slot = comm_slot(c);
        if (slot >= 0 && !g_shm->comms[slot].is_world) {
            w_begin();
            snprintf(g_shm->comms[slot].name, sizeof g_shm->comms[slot].name, "%s", name);
            w_end();
        }
    }
    return rc;
}

static uint64_t win_bits(const MPI_Win *w) {
    uint64_t v = 0;
    memcpy(&v, w, sizeof(MPI_Win) < sizeof v ? sizeof(MPI_Win) : sizeof v);
    return v;
}

static int win_register(void *base, MPI_Aint size, int disp, MPI_Comm c, MPI_Win *w) {
    if (!g_shm) return -1;
    int slot = comm_slot(c);
    w_begin();
    int idx = -1;
    for (int i = 0; i < MQT_MAX_WINS; i++) if (!g_shm->wins[i].live) { idx = i; break; }
    if (idx >= 0) {
        mqt_win *m = &g_shm->wins[idx];
        memset(m, 0, sizeof *m);
        m->base = (uint64_t)(uintptr_t)base;
        m->size = (uint64_t)size;
        m->comm_slot = slot;
        m->disp_unit = disp;
        m->live = 1;
        snprintf(m->name, sizeof m->name, "win#%d", idx);
        g_win_handle[idx] = win_bits(w);
    }
    w_end();
    return idx;
}

int MPI_Win_create(void *base, MPI_Aint size, int disp, MPI_Info info, MPI_Comm c, MPI_Win *w) {
    if (g_in_wrap > 0) return PMPI_Win_create(base, size, disp, info, c, w);
    if (argcheck_on() && base == NULL && size > 0) arg_fault("MPI_Win_create", "NULL base with window size %ld", (long)size);
    g_in_wrap++;
    int rc = PMPI_Win_create(base, size, disp, info, c, w);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) win_register(base, size, disp, c, w);
    return rc;
}

int MPI_Win_allocate(MPI_Aint size, int disp, MPI_Info info, MPI_Comm c, void *baseptr, MPI_Win *w) {
    if (g_in_wrap > 0) return PMPI_Win_allocate(size, disp, info, c, baseptr, w);
    g_in_wrap++;
    int rc = PMPI_Win_allocate(size, disp, info, c, baseptr, w);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) win_register(*(void **)baseptr, size, disp, c, w);
    return rc;
}

/* Shared-memory and dynamic windows (PR 17 review: they were never registered). A dynamic window has no
 * base or size until MPI_Win_attach; it is registered with neither. */
int MPI_Win_allocate_shared(MPI_Aint size, int disp, MPI_Info info, MPI_Comm c, void *baseptr,
                            MPI_Win *w) {
    if (g_in_wrap > 0) return PMPI_Win_allocate_shared(size, disp, info, c, baseptr, w);
    g_in_wrap++;
    int rc = PMPI_Win_allocate_shared(size, disp, info, c, baseptr, w);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) win_register(*(void **)baseptr, size, disp, c, w);
    return rc;
}

int MPI_Win_create_dynamic(MPI_Info info, MPI_Comm c, MPI_Win *w) {
    if (g_in_wrap > 0) return PMPI_Win_create_dynamic(info, c, w);
    g_in_wrap++;
    int rc = PMPI_Win_create_dynamic(info, c, w);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) win_register(NULL, 0, 1, c, w);
    return rc;
}

static mqt_win *win_find(MPI_Win *w) {
    if (!g_shm) return NULL;
    uint64_t bits = win_bits(w);
    for (int i = 0; i < MQT_MAX_WINS; i++)
        if (g_shm->wins[i].live && g_win_handle[i] == bits) return &g_shm->wins[i];
    return NULL;
}

int MPI_Win_set_name(MPI_Win w, const char *name) {
    if (g_in_wrap > 0) return PMPI_Win_set_name(w, name);
    g_in_wrap++;
    int rc = PMPI_Win_set_name(w, name);
    g_in_wrap--;
    mqt_win *m = rc == MPI_SUCCESS && name ? win_find(&w) : NULL;
    if (m) {
        w_begin();
        snprintf(m->name, sizeof m->name, "%s", name);
        w_end();
    }
    return rc;
}

int MPI_Win_free(MPI_Win *w) {
    if (g_in_wrap > 0) return PMPI_Win_free(w);
    mqt_win *m = win_find(w);
    g_in_wrap++;
    int rc = PMPI_Win_free(w);
    g_in_wrap--;
    if (m && rc == MPI_SUCCESS) {
        w_begin();
        m->live = 0;
        w_end();
    }
    return rc;
}

/* ---------------------------------------------------------------- RMA argument checks (WI-042) */
static void check_win_target(const char *call, int rank, MPI_Win win) {
    if (!argcheck_on() || rank == MPI_PROC_NULL) return;
    MPI_Group g;
    int n = -1;
    if (PMPI_Win_get_group(win, &g) != MPI_SUCCESS) return;
    PMPI_Group_size(g, &n);
    PMPI_Group_free(&g);
    if (n >= 0 && (rank < 0 || rank >= n)) arg_fault(call, "invalid target rank %ld (window group size %ld)", (long)rank, (long)n);
}

int MPI_Get(void *obuf, int ocount, MPI_Datatype odt, int target, MPI_Aint disp, int tcount,
            MPI_Datatype tdt, MPI_Win win) {
    if (g_in_wrap > 0) return PMPI_Get(obuf, ocount, odt, target, disp, tcount, tdt, win);
    check_win_target("MPI_Get", target, win);
    check_dtype("MPI_Get", odt);
    check_dtype("MPI_Get", tdt);
    g_in_wrap++;
    int rc = PMPI_Get(obuf, ocount, odt, target, disp, tcount, tdt, win);
    g_in_wrap--;
    return rc;
}

int MPI_Put(const void *obuf, int ocount, MPI_Datatype odt, int target, MPI_Aint disp, int tcount,
            MPI_Datatype tdt, MPI_Win win) {
    if (g_in_wrap > 0) return PMPI_Put(obuf, ocount, odt, target, disp, tcount, tdt, win);
    check_win_target("MPI_Put", target, win);
    check_dtype("MPI_Put", odt);
    check_dtype("MPI_Put", tdt);
    g_in_wrap++;
    int rc = PMPI_Put(obuf, ocount, odt, target, disp, tcount, tdt, win);
    g_in_wrap--;
    return rc;
}

int MPI_Accumulate(const void *obuf, int ocount, MPI_Datatype odt, int target, MPI_Aint disp,
                   int tcount, MPI_Datatype tdt, MPI_Op op, MPI_Win win) {
    if (g_in_wrap > 0) return PMPI_Accumulate(obuf, ocount, odt, target, disp, tcount, tdt, op, win);
    check_win_target("MPI_Accumulate", target, win);
    check_dtype("MPI_Accumulate", odt);
    check_dtype("MPI_Accumulate", tdt);
    g_in_wrap++;
    int rc = PMPI_Accumulate(obuf, ocount, odt, target, disp, tcount, tdt, op, win);
    g_in_wrap--;
    return rc;
}

/* Calls made before MPI_Init (WI-042). */
static void check_initialized(const char *call) {
    int init = 1;
    if (argcheck_on() && PMPI_Initialized(&init) == MPI_SUCCESS && !init)
        arg_fault(call, "called before MPI_Init");
}
int MPI_Comm_rank(MPI_Comm c, int *r) { check_initialized("MPI_Comm_rank"); return PMPI_Comm_rank(c, r); }
int MPI_Comm_size(MPI_Comm c, int *n) { check_initialized("MPI_Comm_size"); return PMPI_Comm_size(c, n); }

/* ---------------------------------------------------------------- blocking point-to-point */

#define BLOCKING_SEND(NAME, MODE)                                                              \
    int NAME(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm) { \
        if (g_in_wrap > 0) return P##NAME(buf, count, dt, dest, tag, comm);                    \
        set_blocked(#NAME);                                                                    \
        int idx = op_add(K_SEND, MODE, dest, tag, comm, count, dt, 1, W_ALL);                  \
        g_in_wrap++;                                                                           \
        int rc = P##NAME(buf, count, dt, dest, tag, comm);                                     \
        g_in_wrap--;                                                                           \
        op_done(idx, NULL);                                                                    \
        set_blocked("");                                                                       \
        return rc;                                                                             \
    }
BLOCKING_SEND(MPI_Send, M_STD)
BLOCKING_SEND(MPI_Ssend, M_SYNC)
BLOCKING_SEND(MPI_Bsend, M_BUF)
BLOCKING_SEND(MPI_Rsend, M_READY)

int MPI_Recv(void *buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm,
             MPI_Status *status) {
    if (g_in_wrap > 0) return PMPI_Recv(buf, count, dt, src, tag, comm, status);
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    set_blocked("MPI_Recv");
    int idx = op_add(K_RECV, M_STD, src, tag, comm, count, dt, 1, W_ALL);
    g_in_wrap++;
    int rc = PMPI_Recv(buf, count, dt, src, tag, comm, st);
    g_in_wrap--;
    op_done(idx, rc == MPI_SUCCESS ? st : NULL);
    set_blocked("");
    return rc;
}

int MPI_Sendrecv(const void *sbuf, int scount, MPI_Datatype sdt, int dest, int stag, void *rbuf,
                 int rcount, MPI_Datatype rdt, int src, int rtag, MPI_Comm comm,
                 MPI_Status *status) {
    if (g_in_wrap > 0) {
        return PMPI_Sendrecv(sbuf, scount, sdt, dest, stag, rbuf, rcount, rdt, src, rtag, comm, status);
    }
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    set_blocked("MPI_Sendrecv");
    if (argcheck_on() && dest != MPI_PROC_NULL && src != MPI_PROC_NULL && scount > 0 && rcount > 0) {
        MPI_Aint sb = (MPI_Aint)(uintptr_t)sbuf, rb = (MPI_Aint)(uintptr_t)rbuf;
        MPI_Aint sn = (MPI_Aint)nbytes(scount, sdt), rn = (MPI_Aint)nbytes(rcount, rdt);
        if (sn > 0 && rn > 0 && sb < rb + rn && rb < sb + sn)
            arg_fault("MPI_Sendrecv", "send and receive buffers overlap");
    }
    int si = op_add(K_SEND, M_STD, dest, stag, comm, scount, sdt, 1, W_ALL);
    int ri = op_add(K_RECV, M_STD, src, rtag, comm, rcount, rdt, 1, W_ALL);
    g_in_wrap++;
    int rc = PMPI_Sendrecv(sbuf, scount, sdt, dest, stag, rbuf, rcount, rdt, src, rtag, comm, st);
    g_in_wrap--;
    op_done(si, NULL);
    op_done(ri, rc == MPI_SUCCESS ? st : NULL);
    set_blocked("");
    return rc;
}

int MPI_Sendrecv_replace(void *buf, int count, MPI_Datatype dt, int dest, int stag, int src,
                         int rtag, MPI_Comm comm, MPI_Status *status) {
    if (g_in_wrap > 0) {
        return PMPI_Sendrecv_replace(buf, count, dt, dest, stag, src, rtag, comm, status);
    }
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    set_blocked("MPI_Sendrecv_replace");
    int si = op_add(K_SEND, M_STD, dest, stag, comm, count, dt, 1, W_ALL);
    int ri = op_add(K_RECV, M_STD, src, rtag, comm, count, dt, 1, W_ALL);
    g_in_wrap++;
    int rc = PMPI_Sendrecv_replace(buf, count, dt, dest, stag, src, rtag, comm, st);
    g_in_wrap--;
    op_done(si, NULL);
    op_done(ri, rc == MPI_SUCCESS ? st : NULL);
    set_blocked("");
    return rc;
}

int MPI_Probe(int src, int tag, MPI_Comm comm, MPI_Status *status) {
    if (g_in_wrap > 0) return PMPI_Probe(src, tag, comm, status);
    set_blocked("MPI_Probe");
    int idx = op_add(K_RECV, M_PROBE, src, tag, comm, 0, MPI_DATATYPE_NULL, 1, W_ALL);
    g_in_wrap++;
    int rc = PMPI_Probe(src, tag, comm, status);
    g_in_wrap--;
    op_done(idx, NULL);
    set_blocked("");
    return rc;
}

/* ---------------------------------------------------------------- nonblocking initiation */

#define NB_SEND(NAME, MODE)                                                                    \
    int NAME(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm,    \
             MPI_Request *req) {                                                               \
        if (g_in_wrap > 0) return P##NAME(buf, count, dt, dest, tag, comm, req);               \
        int idx = op_add(K_SEND, MODE, dest, tag, comm, count, dt, 0, W_NONE);                 \
        g_in_wrap++;                                                                           \
        int rc = P##NAME(buf, count, dt, dest, tag, comm, req);                                \
        g_in_wrap--;                                                                           \
        if (rc == MPI_SUCCESS) op_set_req(idx, req);                                           \
        else op_done(idx, NULL);                                                               \
        return rc;                                                                             \
    }
NB_SEND(MPI_Isend, M_STD)
NB_SEND(MPI_Issend, M_SYNC)
NB_SEND(MPI_Ibsend, M_BUF)
NB_SEND(MPI_Irsend, M_READY)

int MPI_Irecv(void *buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm,
              MPI_Request *req) {
    if (g_in_wrap > 0) return PMPI_Irecv(buf, count, dt, src, tag, comm, req);
    int idx = op_add(K_RECV, M_STD, src, tag, comm, count, dt, 0, W_NONE);
    g_in_wrap++;
    int rc = PMPI_Irecv(buf, count, dt, src, tag, comm, req);
    g_in_wrap--;
    if (rc == MPI_SUCCESS) op_set_req(idx, req);
    else op_done(idx, NULL);
    return rc;
}

/* ---------------------------------------------------------------- completion */

/* A nonblocking collective is in flight (WI-062). */
static void nbc_add(const MPI_Request *r) {
    uint64_t bits = req_bits(r);
    if (!g_shm || bits == 0) return;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MQT_NBC; i++) {
        if (g_nbc[i] == 0) { g_nbc[i] = bits; break; }
    }
    pthread_mutex_unlock(&g_lock);
}

static void complete_bits(uint64_t bits, const MPI_Status *st) {
    if (!g_shm) return;
    jitter();
    pthread_mutex_lock(&g_lock);
    int idx = op_find_req(bits);
    for (int i = 0; bits != 0 && i < MQT_NBC; i++) {
        if (g_nbc[i] == bits) { /* a nonblocking collective completed: the next epoch begins */
            g_nbc[i] = 0;
            g_epoch++;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    op_done(idx, st);
}

static uint64_t *snapshot(const MPI_Request *reqs, int n) {
    uint64_t *b = malloc(sizeof(uint64_t) * (size_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) b[i] = req_bits(&reqs[i]);
    return b;
}

static void clear_wait(void) {
    if (!g_shm) return;
    w_begin();
    for (int i = 0; i < MQT_MAX_OPS; i++) {
        if (g_shm->ops[i].kind != K_FREE && !g_shm->ops[i].blocking) g_shm->ops[i].wait = W_NONE;
    }
    w_end();
}

int MPI_Wait(MPI_Request *req, MPI_Status *status) {
    if (g_in_wrap > 0) return PMPI_Wait(req, status);
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    uint64_t bits = req_bits(req);
    set_blocked("MPI_Wait");
    mark_wait(req, 1, W_ALL);
    g_in_wrap++;
    int rc = PMPI_Wait(req, st);
    g_in_wrap--;
    complete_bits(bits, rc == MPI_SUCCESS ? st : NULL);
    clear_wait();
    set_blocked("");
    return rc;
}

int MPI_Waitall(int n, MPI_Request reqs[], MPI_Status statuses[]) {
    if (g_in_wrap > 0) return PMPI_Waitall(n, reqs, statuses);
    MPI_Status *st = statuses;
    MPI_Status *own = NULL;
    if (statuses == MPI_STATUSES_IGNORE) {
        own = malloc(sizeof(MPI_Status) * (size_t)(n > 0 ? n : 1));
        st = own;
    }
    uint64_t *bits = snapshot(reqs, n);
    set_blocked("MPI_Waitall");
    mark_wait(reqs, n, W_ALL);
    g_in_wrap++;
    int rc = PMPI_Waitall(n, reqs, st);
    g_in_wrap--;
    for (int i = 0; i < n; i++) complete_bits(bits[i], rc == MPI_SUCCESS ? &st[i] : NULL);
    clear_wait();
    set_blocked("");
    free(bits);
    free(own);
    return rc;
}

int MPI_Waitany(int n, MPI_Request reqs[], int *index, MPI_Status *status) {
    if (g_in_wrap > 0) return PMPI_Waitany(n, reqs, index, status);
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    uint64_t *bits = snapshot(reqs, n);
    set_blocked("MPI_Waitany");
    mark_wait(reqs, n, W_ANY);
    g_in_wrap++;
    int rc = PMPI_Waitany(n, reqs, index, st);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && *index != MPI_UNDEFINED && *index >= 0 && *index < n)
        complete_bits(bits[*index], st);
    clear_wait();
    set_blocked("");
    free(bits);
    return rc;
}

int MPI_Waitsome(int n, MPI_Request reqs[], int *outcount, int indices[], MPI_Status statuses[]) {
    if (g_in_wrap > 0) return PMPI_Waitsome(n, reqs, outcount, indices, statuses);
    MPI_Status *st = statuses;
    MPI_Status *own = NULL;
    if (statuses == MPI_STATUSES_IGNORE) {
        own = malloc(sizeof(MPI_Status) * (size_t)(n > 0 ? n : 1));
        st = own;
    }
    uint64_t *bits = snapshot(reqs, n);
    set_blocked("MPI_Waitsome");
    mark_wait(reqs, n, W_ANY);
    g_in_wrap++;
    int rc = PMPI_Waitsome(n, reqs, outcount, indices, st);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && *outcount != MPI_UNDEFINED) {
        for (int k = 0; k < *outcount; k++) {
            if (indices[k] >= 0 && indices[k] < n) complete_bits(bits[indices[k]], &st[k]);
        }
    }
    clear_wait();
    set_blocked("");
    free(bits);
    free(own);
    return rc;
}

int MPI_Test(MPI_Request *req, int *flag, MPI_Status *status) {
    if (g_in_wrap > 0) return PMPI_Test(req, flag, status);
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    uint64_t bits = req_bits(req);
    g_in_wrap++;
    int rc = PMPI_Test(req, flag, st);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && *flag) complete_bits(bits, st);
    return rc;
}

int MPI_Testall(int n, MPI_Request reqs[], int *flag, MPI_Status statuses[]) {
    if (g_in_wrap > 0) return PMPI_Testall(n, reqs, flag, statuses);
    MPI_Status *st = statuses;
    MPI_Status *own = NULL;
    if (statuses == MPI_STATUSES_IGNORE) {
        own = malloc(sizeof(MPI_Status) * (size_t)(n > 0 ? n : 1));
        st = own;
    }
    uint64_t *bits = snapshot(reqs, n);
    g_in_wrap++;
    int rc = PMPI_Testall(n, reqs, flag, st);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && *flag) {
        for (int i = 0; i < n; i++) complete_bits(bits[i], &st[i]);
    }
    free(bits);
    free(own);
    return rc;
}

int MPI_Testany(int n, MPI_Request reqs[], int *index, int *flag, MPI_Status *status) {
    if (g_in_wrap > 0) return PMPI_Testany(n, reqs, index, flag, status);
    MPI_Status local;
    MPI_Status *st = status == MPI_STATUS_IGNORE ? &local : status;
    uint64_t *bits = snapshot(reqs, n);
    g_in_wrap++;
    int rc = PMPI_Testany(n, reqs, index, flag, st);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && *flag && *index != MPI_UNDEFINED && *index >= 0 && *index < n)
        complete_bits(bits[*index], st);
    free(bits);
    return rc;
}

int MPI_Testsome(int n, MPI_Request reqs[], int *outcount, int indices[], MPI_Status statuses[]) {
    if (g_in_wrap > 0) return PMPI_Testsome(n, reqs, outcount, indices, statuses);
    MPI_Status *st = statuses;
    MPI_Status *own = NULL;
    if (statuses == MPI_STATUSES_IGNORE) {
        own = malloc(sizeof(MPI_Status) * (size_t)(n > 0 ? n : 1));
        st = own;
    }
    uint64_t *bits = snapshot(reqs, n);
    g_in_wrap++;
    int rc = PMPI_Testsome(n, reqs, outcount, indices, st);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && *outcount != MPI_UNDEFINED) {
        for (int k = 0; k < *outcount; k++) {
            if (indices[k] >= 0 && indices[k] < n) complete_bits(bits[indices[k]], &st[k]);
        }
    }
    free(bits);
    free(own);
    return rc;
}

/* ---------------------------------------------------------------- persistent requests (WI-099) */

static void persist_add(const MPI_Request *r, int kind, int mode, int peer_local, int tag,
                        MPI_Comm comm, int count, MPI_Datatype dt, void *ra) {
    uint64_t bits = r ? req_bits(r) : 0;
    if (!g_shm || bits == 0) return;
    pthread_mutex_lock(&g_lock);
    int free_i = -1;
    for (int i = 0; i < MQT_MAX_PERSIST; i++) {
        if (g_persist[i].used && g_persist[i].req == bits) { free_i = i; break; }
        if (!g_persist[i].used && free_i < 0) free_i = i;
    }
    if (free_i < 0) {
        /* Table full: this request is not tracked, so a hang among such requests would be missed.
         * Say so once rather than silently (PR 17 review). */
        static int warned = 0;
        if (!warned) {
            warned = 1;
            fprintf(stderr,
                    "mpidbg: more than %d persistent requests alive on this rank; later ones are not "
                    "shown in message queues\n",
                    MQT_MAX_PERSIST);
        }
    }
    if (free_i >= 0) {
        mqt_persist *p = &g_persist[free_i];
        p->req = bits;
        p->kind = kind;
        p->mode = mode;
        p->peer_local = peer_local;
        p->tag = tag;
        p->count = count;
        p->comm = comm;
        p->dt = dt;
        p->ra = ra;
        p->used = 1;
    }
    pthread_mutex_unlock(&g_lock);
}

static int persist_start_op(const MPI_Request *r, void *ra) {
    uint64_t bits = r ? req_bits(r) : 0;
    if (!g_shm || bits == 0) return -1;
    mqt_persist p;
    int found = 0;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MQT_MAX_PERSIST; i++) {
        if (g_persist[i].used && g_persist[i].req == bits) {
            p = g_persist[i];
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    if (!found) return -1;
    int idx = op_add_ra(p.kind, p.mode, p.peer_local, p.tag, p.comm, p.count, p.dt, 0, W_NONE,
                        ra ? ra : p.ra);
    if (idx >= 0) op_set_req(idx, r);
    return idx;
}

static void persist_remove(uint64_t bits) {
    if (bits == 0) return;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MQT_MAX_PERSIST; i++) {
        if (g_persist[i].used && g_persist[i].req == bits) {
            g_persist[i].used = 0;
            g_persist[i].req = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

#define PERSIST_SEND_INIT(NAME, MODE)                                                          \
    int NAME(const void *buf, int count, MPI_Datatype dt, int dest, int tag, MPI_Comm comm,    \
             MPI_Request *req) {                                                               \
        if (g_in_wrap > 0) return P##NAME(buf, count, dt, dest, tag, comm, req);               \
        g_in_wrap++;                                                                           \
        int rc = P##NAME(buf, count, dt, dest, tag, comm, req);                                \
        g_in_wrap--;                                                                           \
        if (rc == MPI_SUCCESS && req)                                                          \
            persist_add(req, K_SEND, MODE, dest, tag, comm, count, dt,                         \
                        __builtin_return_address(0));                                          \
        return rc;                                                                             \
    }
PERSIST_SEND_INIT(MPI_Send_init, M_STD)
PERSIST_SEND_INIT(MPI_Ssend_init, M_SYNC)
PERSIST_SEND_INIT(MPI_Bsend_init, M_BUF)
PERSIST_SEND_INIT(MPI_Rsend_init, M_READY)

int MPI_Recv_init(void *buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm,
                  MPI_Request *req) {
    if (g_in_wrap > 0) return PMPI_Recv_init(buf, count, dt, src, tag, comm, req);
    g_in_wrap++;
    int rc = PMPI_Recv_init(buf, count, dt, src, tag, comm, req);
    g_in_wrap--;
    if (rc == MPI_SUCCESS && req)
        persist_add(req, K_RECV, M_STD, src, tag, comm, count, dt, __builtin_return_address(0));
    return rc;
}

int MPI_Start(MPI_Request *req) {
    if (g_in_wrap > 0) return PMPI_Start(req);
    int idx = persist_start_op(req, __builtin_return_address(0));
    g_in_wrap++;
    int rc = PMPI_Start(req);
    g_in_wrap--;
    if (rc != MPI_SUCCESS) op_done(idx, NULL);
    return rc;
}

int MPI_Startall(int n, MPI_Request reqs[]) {
    if (g_in_wrap > 0) return PMPI_Startall(n, reqs);
    int *idxs = malloc(sizeof(int) * (size_t)(n > 0 ? n : 1));
    void *ra = __builtin_return_address(0);
    if (idxs) {
        for (int i = 0; i < n; i++) idxs[i] = persist_start_op(&reqs[i], ra);
    }
    g_in_wrap++;
    int rc = PMPI_Startall(n, reqs);
    g_in_wrap--;
    if (idxs) {
        if (rc != MPI_SUCCESS) {
            for (int i = 0; i < n; i++) op_done(idxs[i], NULL);
        }
        free(idxs);
    }
    return rc;
}

int MPI_Request_free(MPI_Request *req) {
    if (g_in_wrap > 0) return PMPI_Request_free(req);
    uint64_t bits = req_bits(req);
    g_in_wrap++;
    int rc = PMPI_Request_free(req);
    g_in_wrap--;
    persist_remove(bits);
    complete_bits(bits, NULL);
    return rc;
}

/* ---------------------------------------------------------------- collectives (WI-011, WI-033) */

#define COLL_EXO(NAME, PARAMS, ARGS, COMM, ROOT, DT, CNT, OP)           \
    int NAME PARAMS {                                                   \
        if (g_in_wrap > 0) return P##NAME ARGS;                         \
        coll_begin(#NAME, (COMM), (ROOT), (DT), (int64_t)(CNT), (OP),   \
                   __builtin_return_address(0));                        \
        g_in_wrap++;                                                    \
        int rc = P##NAME ARGS;                                          \
        g_in_wrap--;                                                    \
        coll_end();                                                     \
        return rc;                                                      \
    }
#define COLL_EX(NAME, PARAMS, ARGS, COMM, ROOT, DT, CNT) \
    COLL_EXO(NAME, PARAMS, ARGS, COMM, ROOT, DT, CNT, MPI_OP_NULL)

COLL_EX(MPI_Barrier, (MPI_Comm c), (c), c, -1, MPI_DATATYPE_NULL, -1)
COLL_EX(MPI_Bcast, (void *b, int n, MPI_Datatype t, int root, MPI_Comm c), (b, n, t, root, c),
        c, root, t, n)
COLL_EXO(MPI_Reduce,
        (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, int root, MPI_Comm c),
        (s, r, n, t, op, root, c), c, root, t, n, op)
COLL_EXO(MPI_Allreduce, (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c),
        (s, r, n, t, op, c), c, -1, t, n, op)
COLL_EX(MPI_Gather,
        (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, int root,
         MPI_Comm c),
        (s, sn, st, r, rn, rt, root, c), c, root,
        (s == MPI_IN_PLACE ? rt : st), (s == MPI_IN_PLACE ? rn : sn))
COLL_EX(MPI_Gatherv,
        (const void *s, int sn, MPI_Datatype st, void *r, const int *rcnts, const int *displs,
         MPI_Datatype rt, int root, MPI_Comm c),
        (s, sn, st, r, rcnts, displs, rt, root, c), c, root,
        (s == MPI_IN_PLACE ? rt : st), (s == MPI_IN_PLACE ? -1 : sn))
COLL_EX(MPI_Scatter,
        (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, int root,
         MPI_Comm c),
        (s, sn, st, r, rn, rt, root, c), c, root,
        (r == MPI_IN_PLACE ? st : rt), (r == MPI_IN_PLACE ? sn : rn))
COLL_EX(MPI_Scatterv,
        (const void *s, const int *scnts, const int *displs, MPI_Datatype st, void *r, int rn,
         MPI_Datatype rt, int root, MPI_Comm c),
        (s, scnts, displs, st, r, rn, rt, root, c), c, root,
        (r == MPI_IN_PLACE ? st : rt), (r == MPI_IN_PLACE ? -1 : rn))
COLL_EX(MPI_Allgather,
        (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, MPI_Comm c),
        (s, sn, st, r, rn, rt, c), c, -1,
        (s == MPI_IN_PLACE ? rt : st), (s == MPI_IN_PLACE ? rn : sn))
COLL_EX(MPI_Allgatherv,
        (const void *s, int sn, MPI_Datatype st, void *r, const int *rcnts, const int *displs,
         MPI_Datatype rt, MPI_Comm c),
        (s, sn, st, r, rcnts, displs, rt, c), c, -1,
        (s == MPI_IN_PLACE ? rt : st), (s == MPI_IN_PLACE ? -1 : sn))
COLL_EX(MPI_Alltoall,
        (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, MPI_Comm c),
        (s, sn, st, r, rn, rt, c), c, -1,
        (s == MPI_IN_PLACE ? rt : st), (s == MPI_IN_PLACE ? rn : sn))
COLL_EX(MPI_Alltoallv,
        (const void *s, const int *scnts, const int *sdispls, MPI_Datatype st, void *r,
         const int *rcnts, const int *rdispls, MPI_Datatype rt, MPI_Comm c),
        (s, scnts, sdispls, st, r, rcnts, rdispls, rt, c), c, -1,
        (s == MPI_IN_PLACE ? rt : st), -1)
COLL_EXO(MPI_Reduce_scatter,
        (const void *s, void *r, const int *rcnts, MPI_Datatype t, MPI_Op op, MPI_Comm c),
        (s, r, rcnts, t, op, c), c, -1, t, -1, op)
COLL_EXO(MPI_Reduce_scatter_block,
        (const void *s, void *r, int rcnt, MPI_Datatype t, MPI_Op op, MPI_Comm c),
        (s, r, rcnt, t, op, c), c, -1, t, rcnt, op)
COLL_EXO(MPI_Scan, (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c),
        (s, r, n, t, op, c), c, -1, t, n, op)
COLL_EXO(MPI_Exscan, (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c),
        (s, r, n, t, op, c), c, -1, t, n, op)
/* Collective MPI-IO: recorded on MPI_COMM_WORLD only for a file opened on world's group (file_coll_comm). */
#define FILE_COLL_EX(NAME, PARAMS, ARGS, FH, DT, CNT)                      \
    int NAME PARAMS {                                                      \
        if (g_in_wrap > 0) return P##NAME ARGS;                            \
        MPI_Comm fc = file_coll_comm(FH);                                  \
        if (fc != MPI_COMM_NULL)                                           \
            coll_begin(#NAME, fc, -1, (DT), (int64_t)(CNT), MPI_OP_NULL,   \
                       __builtin_return_address(0));                       \
        g_in_wrap++;                                                       \
        int rc = P##NAME ARGS;                                             \
        g_in_wrap--;                                                       \
        if (fc != MPI_COMM_NULL) coll_end();                               \
        return rc;                                                         \
    }
FILE_COLL_EX(MPI_File_write_all,
             (MPI_File fh, const void *buf, int count, MPI_Datatype dt, MPI_Status *st),
             (fh, buf, count, dt, st), fh, dt, count)
FILE_COLL_EX(MPI_File_read_all,
             (MPI_File fh, void *buf, int count, MPI_Datatype dt, MPI_Status *st),
             (fh, buf, count, dt, st), fh, dt, count)
FILE_COLL_EX(MPI_File_write_at_all,
             (MPI_File fh, MPI_Offset off, const void *buf, int count, MPI_Datatype dt, MPI_Status *st),
             (fh, off, buf, count, dt, st), fh, dt, count)
FILE_COLL_EX(MPI_File_read_at_all,
             (MPI_File fh, MPI_Offset off, void *buf, int count, MPI_Datatype dt, MPI_Status *st),
             (fh, off, buf, count, dt, st), fh, dt, count)

/* ---------------------------------------------------------------- nonblocking collectives (WI-062)
 * Only their completion matters here: it ends an epoch (see g_epoch). They are not entered in the collective history. */
#define NBC_WRAP(NAME, PARAMS, ARGS)                       \
    int NAME PARAMS {                                      \
        if (g_in_wrap > 0) return P##NAME ARGS;            \
        jitter();                                          \
        g_in_wrap++;                                       \
        int rc = P##NAME ARGS;                             \
        g_in_wrap--;                                       \
        if (rc == MPI_SUCCESS) nbc_add(rq);                \
        return rc;                                         \
    }
NBC_WRAP(MPI_Ibarrier, (MPI_Comm c, MPI_Request *rq), (c, rq))
NBC_WRAP(MPI_Ibcast, (void *b, int n, MPI_Datatype t, int root, MPI_Comm c, MPI_Request *rq), (b, n, t, root, c, rq))
NBC_WRAP(MPI_Iallreduce,
         (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c, MPI_Request *rq),
         (s, r, n, t, op, c, rq))
NBC_WRAP(MPI_Ireduce,
         (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, int root, MPI_Comm c, MPI_Request *rq),
         (s, r, n, t, op, root, c, rq))
#if defined(MPI_VERSION) && MPI_VERSION >= 3
NBC_WRAP(MPI_Igather,
         (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, int root, MPI_Comm c, MPI_Request *rq),
         (s, sn, st, r, rn, rt, root, c, rq))
NBC_WRAP(MPI_Igatherv,
         (const void *s, int sn, MPI_Datatype st, void *r, const int *rcnts, const int *displs, MPI_Datatype rt, int root, MPI_Comm c, MPI_Request *rq),
         (s, sn, st, r, rcnts, displs, rt, root, c, rq))
NBC_WRAP(MPI_Iscatter,
         (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, int root, MPI_Comm c, MPI_Request *rq),
         (s, sn, st, r, rn, rt, root, c, rq))
NBC_WRAP(MPI_Iscatterv,
         (const void *s, const int *scnts, const int *displs, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, int root, MPI_Comm c, MPI_Request *rq),
         (s, scnts, displs, st, r, rn, rt, root, c, rq))
NBC_WRAP(MPI_Iallgather,
         (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, MPI_Comm c, MPI_Request *rq),
         (s, sn, st, r, rn, rt, c, rq))
NBC_WRAP(MPI_Iallgatherv,
         (const void *s, int sn, MPI_Datatype st, void *r, const int *rcnts, const int *displs, MPI_Datatype rt, MPI_Comm c, MPI_Request *rq),
         (s, sn, st, r, rcnts, displs, rt, c, rq))
NBC_WRAP(MPI_Ialltoall,
         (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, MPI_Comm c, MPI_Request *rq),
         (s, sn, st, r, rn, rt, c, rq))
NBC_WRAP(MPI_Ialltoallv,
         (const void *s, const int *scnts, const int *sdispls, MPI_Datatype st, void *r, const int *rcnts, const int *rdispls, MPI_Datatype rt, MPI_Comm c, MPI_Request *rq),
         (s, scnts, sdispls, st, r, rcnts, rdispls, rt, c, rq))
NBC_WRAP(MPI_Ialltoallw,
         (const void *s, const int *scnts, const int *sdispls, const MPI_Datatype *st, void *r, const int *rcnts, const int *rdispls, const MPI_Datatype *rt, MPI_Comm c, MPI_Request *rq),
         (s, scnts, sdispls, st, r, rcnts, rdispls, rt, c, rq))
NBC_WRAP(MPI_Ireduce_scatter,
         (const void *s, void *r, const int *rcnts, MPI_Datatype t, MPI_Op op, MPI_Comm c, MPI_Request *rq),
         (s, r, rcnts, t, op, c, rq))
NBC_WRAP(MPI_Ireduce_scatter_block,
         (const void *s, void *r, int rcnt, MPI_Datatype t, MPI_Op op, MPI_Comm c, MPI_Request *rq),
         (s, r, rcnt, t, op, c, rq))
NBC_WRAP(MPI_Iscan,
         (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c, MPI_Request *rq),
         (s, r, n, t, op, c, rq))
NBC_WRAP(MPI_Iexscan,
         (const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c, MPI_Request *rq),
         (s, r, n, t, op, c, rq))

/* Neighborhood collectives (MPI-3.0). */
COLL_EX(MPI_Neighbor_allgather,
        (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, MPI_Comm c),
        (s, sn, st, r, rn, rt, c), c, -1, st, sn)
COLL_EX(MPI_Neighbor_allgatherv,
        (const void *s, int sn, MPI_Datatype st, void *r, const int *rcnts, const int *displs, MPI_Datatype rt, MPI_Comm c),
        (s, sn, st, r, rcnts, displs, rt, c), c, -1, st, sn)
COLL_EX(MPI_Neighbor_alltoall,
        (const void *s, int sn, MPI_Datatype st, void *r, int rn, MPI_Datatype rt, MPI_Comm c),
        (s, sn, st, r, rn, rt, c), c, -1, st, sn)
COLL_EX(MPI_Neighbor_alltoallv,
        (const void *s, const int *scnts, const int *sdispls, MPI_Datatype st, void *r, const int *rcnts, const int *rdispls, MPI_Datatype rt, MPI_Comm c),
        (s, scnts, sdispls, st, r, rcnts, rdispls, rt, c), c, -1, st, -1)
COLL_EX(MPI_Neighbor_alltoallw,
        (const void *s, const int *scnts, const MPI_Aint *sdispls, const MPI_Datatype *st, void *r, const int *rcnts, const MPI_Aint *rdispls, const MPI_Datatype *rt, MPI_Comm c),
        (s, scnts, sdispls, st, r, rcnts, rdispls, rt, c), c, -1, MPI_DATATYPE_NULL, -1)
#endif

/* ---------------------------------------------------------------- Fortran PMPI bindings (WI-092, WI-099)
 * Interposes `use mpi` / `mpif.h` (`mpi_*_`), `use mpi_f08` (`mpi_*_f08_`), and TS 29113
 * assumed-type/assumed-rank (`mpi_*_f08ts_`) entry points for init, communicators, RMA,
 * point-to-point, persistent requests, completion, collectives, and collective file I/O.
 * Uses `g_in_wrap` so implementations where Fortran wrappers delegate to C `MPI_*` never
 * double-count or double-register, resolves Fortran sentinels and `MPI_Status_f082c` via `dlsym`
 * to keep zero link-time dependency on Fortran MPI libraries, and verifies the runtime Fortran
 * default `INTEGER` width matches `sizeof(MPI_Fint)`. */

#define FWEAK(name) extern void name() __attribute__((weak))

/* The next implementation of a Fortran MPI routine could not be found (typically the Fortran MPI library was loaded
 * with dlopen(RTLD_LOCAL), where neither the weak pmpi_ symbol nor dlsym(RTLD_NEXT) can see it). Returning quietly
 * would swallow the call: no message sent, no `ierror` written, MPI_Init never run, and the program would hang or
 * read garbage. Say so and stop instead. */
static void f_next_missing(const char *name) __attribute__((noreturn));
static void f_next_missing(const char *name) {
    fprintf(stderr,
            "mpidbg: the PMPI tracker cannot find the MPI library's own %s (is the Fortran MPI library loaded "
            "with RTLD_LOCAL?); aborting rather than silently skipping the call. Run without --msgq to avoid this.\n",
            name);
    abort();
}

/* Fortran sentinel addresses (MPI_STATUS_IGNORE, MPI_STATUSES_IGNORE, MPI_IN_PLACE) come in two forms:
 * - a symbol that *is* the sentinel (Open MPI `mpi_fortran_in_place_`, a common block), compared by address;
 * - a pointer variable that *holds* the sentinel's address (MPICH `MPI_F_STATUS_IGNORE`,
 *   `MPIR_F_MPI_IN_PLACE`), which MPICH fills in lazily from `mpirinitc_` on the first Fortran MPI call.
 * The second form is read at every check, never cached: reading it once could cache NULL before MPICH set
 * it, and comparing against the variable's own address never matched (PR 17 review: Fortran MPI_IN_PLACE
 * was never recognised on MPICH, so a root-only in-place Gather looked like a count mismatch).
 * MPICH's `/MPIFCMB5/` and `/MPIFCMB9/` hold MPI_UNWEIGHTED and MPI_WEIGHTS_EMPTY, not status sentinels. */
struct f_sentinels {
    int resolved;
    int n_addr, n_var;
    const void *addr[8];
    void *const *var[8];
};

static void f_sentinels_resolve(struct f_sentinels *t, const char *const *addr_syms,
                                const char *const *var_syms) {
    if (t->resolved) return;
    t->n_addr = t->n_var = 0;
    for (; addr_syms && *addr_syms && t->n_addr < 8; addr_syms++) {
        const void *v = dlsym(RTLD_DEFAULT, *addr_syms);
        if (v) t->addr[t->n_addr++] = v;
    }
    for (; var_syms && *var_syms && t->n_var < 8; var_syms++) {
        void *const *pp = (void *const *)dlsym(RTLD_DEFAULT, *var_syms);
        if (pp) t->var[t->n_var++] = pp;
    }
    if (g_shm) t->resolved = 1;
}

static int f_sentinels_match(const struct f_sentinels *t, const void *p) {
    for (int i = 0; i < t->n_addr; i++)
        if (p == t->addr[i]) return 1;
    for (int i = 0; i < t->n_var; i++) {
        const void *cur = *t->var[i];
        if (cur && p == cur) return 1;
    }
    return 0;
}

static int f_status_is_ignored(const void *st) {
    if (!st) return 1;
    static struct f_sentinels t;
    static const char *const addr_syms[] = {"mpi_fortran_status_ignore_", "mpi_status_ignore_",
                                            "MPIR_F08_MPI_STATUS_IGNORE_OBJ", NULL};
    static const char *const var_syms[] = {"MPI_F_STATUS_IGNORE", "MPI_F08_STATUS_IGNORE",
                                           "MPIR_F_MPI_STATUS_IGNORE", NULL};
    f_sentinels_resolve(&t, addr_syms, var_syms);
    return f_sentinels_match(&t, st);
}

static int f_statuses_is_ignored(const void *sts) {
    if (!sts) return 1;
    static struct f_sentinels t;
    static const char *const addr_syms[] = {"mpi_fortran_statuses_ignore_", "mpi_statuses_ignore_",
                                            "MPIR_F08_MPI_STATUSES_IGNORE_OBJ", NULL};
    static const char *const var_syms[] = {"MPI_F_STATUSES_IGNORE", "MPI_F08_STATUSES_IGNORE",
                                           "MPIR_F_MPI_STATUSES_IGNORE", NULL};
    f_sentinels_resolve(&t, addr_syms, var_syms);
    return f_sentinels_match(&t, sts);
}

static int f_is_in_place_ptr(const void *buf) {
    if (!buf) return 0;
    if (buf == MPI_IN_PLACE) return 1;
    static struct f_sentinels t;
    static const char *const addr_syms[] = {"mpi_fortran_in_place_", "mpi_in_place_", "mpifcmb2_",
                                            "MPIR_F08_MPI_IN_PLACE", NULL};
    static const char *const var_syms[] = {"MPIR_F_MPI_IN_PLACE", NULL};
    f_sentinels_resolve(&t, addr_syms, var_syms);
    return f_sentinels_match(&t, buf);
}

/* For `_f08ts_` (TS 29113 CFI_cdesc_t *), the first member is `void *base_addr`. */
static int f_is_in_place_ex(const void *buf, int is_ts) {
    if (!buf) return 0;
    if (f_is_in_place_ptr(buf)) return 1;
    if (is_ts) {
        const void *base_addr = *(void *const *)buf;
        if (f_is_in_place_ptr(base_addr)) return 1;
    }
    return 0;
}

static size_t f_status_stride(void) {
#ifdef MPI_F_STATUS_SIZE
    return (size_t)MPI_F_STATUS_SIZE;
#else
    return sizeof(MPI_Status) / sizeof(MPI_Fint);
#endif
}

static size_t f_status_bytes(int is_f08) {
/* `MPI_F08_status` was standardised in MPI-4.0 (Open MPI 4.1 defines MPI_VERSION == 3 without it;
 * there `MPI_F_STATUS_SIZE * sizeof(MPI_Fint)` is identical to the F08 status size). */
#if defined(MPI_VERSION) && MPI_VERSION >= 4
    if (is_f08) return sizeof(MPI_F08_status);
#else
    (void)is_f08;
#endif
    return f_status_stride() * sizeof(MPI_Fint);
}

/* Convert a Fortran MPI status (`MPI_Fint[MPI_STATUS_SIZE]` or `type(MPI_Status)` / `MPI_F08_status`)
 * into a C `MPI_Status`. For `mpi_f08` entry points, use `MPI_Status_f082c` (resolved via `dlsym`
 * because some implementations such as Cray MPICH export it in `libmpichf90.so` without declaring it
 * in C `mpi.h`) and fall back to `PMPI_Status_f2c` only when unavailable (WI-099). */
static int f_status_to_c(const void *fst, int is_f08, MPI_Status *c_st) {
    if (!fst || f_status_is_ignored(fst)) return 0;
    if (is_f08) {
        static int resolved = 0;
        static int (*f082c)(const void *, MPI_Status *) = NULL;
        if (!resolved) {
            f082c = (int (*)(const void *, MPI_Status *))dlsym(RTLD_DEFAULT, "PMPI_Status_f082c");
            if (!f082c) f082c = (int (*)(const void *, MPI_Status *))dlsym(RTLD_DEFAULT, "MPI_Status_f082c");
            if (g_shm) resolved = 1;
        }
        if (f082c) return f082c(fst, c_st) == MPI_SUCCESS;
    }
    return PMPI_Status_f2c((const MPI_Fint *)fst, c_st) == MPI_SUCCESS;
}

static uint64_t f_req_bits(MPI_Fint freq) {
    MPI_Request cr = MPI_Request_f2c(freq);
    return req_bits(&cr);
}

static void f_mark_wait(const MPI_Fint *freqs, int n, uint32_t wait) {
    if (!g_shm || !freqs || n <= 0) return;
    w_begin();
    for (int i = 0; i < n; i++) {
        int idx = op_find_req(f_req_bits(freqs[i]));
        if (idx >= 0) g_shm->ops[idx].wait = wait;
    }
    w_end();
}

static uint64_t *f_snapshot(const MPI_Fint *freqs, int n) {
    uint64_t *b = malloc(sizeof(uint64_t) * (size_t)(n > 0 ? n : 1));
    if (!b) return NULL;
    for (int i = 0; i < n; i++) b[i] = f_req_bits(freqs[i]);
    return b;
}

static void f_track(MPI_Fint *newcomm, int cart) {
    if (!newcomm) return;
    MPI_Comm c = MPI_Comm_f2c(*newcomm);
    if (c == MPI_COMM_NULL) return;
    int slot = track_new_comm(c);
    if (cart) record_cart(slot, c);
}

static void f_copy_trimmed_string(char *dst, size_t dst_sz, const char *src, size_t src_len) {
    if (!dst || dst_sz == 0) return;
    if (!src) { dst[0] = 0; return; }
    size_t n = src_len < dst_sz - 1 ? src_len : dst_sz - 1;
    memcpy(dst, src, n);
    while (n > 0 && dst[n - 1] == ' ') n--; /* Fortran strings are blank padded */
    dst[n] = 0;
}

/* Declare weak `pmpi_*_`, `pmpi_*_f08_`, and `pmpi_*_f08ts_` targets; fall back to `dlsym(RTLD_NEXT, ...)`
 * when an MPI implementation (e.g. Cray MPICH) does not export `pmpi_*_f08*`. */
#define FWEAK_PAIR(base) \
    FWEAK(pmpi_##base##_); \
    FWEAK(pmpi_##base##_f08_); \
    FWEAK(pmpi_##base##_f08ts_)

#define F_TARGET(BASE, SUF)                                                                       \
    static void (*f_next)() = NULL;                                                               \
    if (!f_next) {                                                                                \
        f_next = pmpi_##BASE##SUF;                                                                \
        if (!f_next) f_next = (void (*)())dlsym(RTLD_NEXT, "mpi_" #BASE #SUF);                    \
    }                                                                                             \
    if (!f_next) f_next_missing("mpi_" #BASE #SUF);

FWEAK_PAIR(init);
FWEAK_PAIR(init_thread);
FWEAK_PAIR(finalize);
FWEAK_PAIR(comm_dup);
FWEAK_PAIR(comm_split);
FWEAK_PAIR(comm_split_type);
FWEAK_PAIR(comm_create);
FWEAK_PAIR(comm_create_group);
FWEAK_PAIR(cart_create);
FWEAK_PAIR(cart_sub);
FWEAK_PAIR(comm_set_errhandler);
FWEAK_PAIR(comm_set_name);
FWEAK_PAIR(win_create);
FWEAK_PAIR(win_allocate);
FWEAK_PAIR(win_allocate_cptr);
FWEAK_PAIR(win_allocate_shared);
FWEAK_PAIR(win_allocate_shared_cptr);
FWEAK_PAIR(win_create_dynamic);
FWEAK_PAIR(win_free);
FWEAK_PAIR(win_set_name);
FWEAK_PAIR(get);
FWEAK_PAIR(put);
FWEAK_PAIR(accumulate);
FWEAK_PAIR(send);
FWEAK_PAIR(ssend);
FWEAK_PAIR(bsend);
FWEAK_PAIR(rsend);
FWEAK_PAIR(recv);
FWEAK_PAIR(sendrecv);
FWEAK_PAIR(sendrecv_replace);
FWEAK_PAIR(probe);
FWEAK_PAIR(isend);
FWEAK_PAIR(issend);
FWEAK_PAIR(ibsend);
FWEAK_PAIR(irsend);
FWEAK_PAIR(irecv);
FWEAK_PAIR(send_init);
FWEAK_PAIR(ssend_init);
FWEAK_PAIR(bsend_init);
FWEAK_PAIR(rsend_init);
FWEAK_PAIR(recv_init);
FWEAK_PAIR(start);
FWEAK_PAIR(startall);
FWEAK_PAIR(wait);
FWEAK_PAIR(waitall);
FWEAK_PAIR(waitany);
FWEAK_PAIR(waitsome);
FWEAK_PAIR(test);
FWEAK_PAIR(testall);
FWEAK_PAIR(testany);
FWEAK_PAIR(testsome);
FWEAK_PAIR(request_free);
FWEAK_PAIR(barrier);
FWEAK_PAIR(bcast);
FWEAK_PAIR(reduce);
FWEAK_PAIR(allreduce);
FWEAK_PAIR(gather);
FWEAK_PAIR(gatherv);
FWEAK_PAIR(scatter);
FWEAK_PAIR(scatterv);
FWEAK_PAIR(allgather);
FWEAK_PAIR(allgatherv);
FWEAK_PAIR(alltoall);
FWEAK_PAIR(alltoallv);
FWEAK_PAIR(reduce_scatter);
FWEAK_PAIR(reduce_scatter_block);
FWEAK_PAIR(scan);
FWEAK_PAIR(exscan);
FWEAK_PAIR(file_write_all);
FWEAK_PAIR(file_read_all);
FWEAK_PAIR(file_write_at_all);
FWEAK_PAIR(file_read_at_all);
FWEAK_PAIR(ibarrier);
FWEAK_PAIR(ibcast);
FWEAK_PAIR(iallreduce);
FWEAK_PAIR(ireduce);

#define F_INIT(SUF)                                                    \
    void mpi_init##SUF(MPI_Fint *ierr) {                               \
        F_TARGET(init, SUF)                                            \
        if (g_in_wrap > 0) { f_next(ierr); return; }                   \
        MPI_Fint local_ierr = MPI_SUCCESS;                             \
        g_in_wrap++;                                                   \
        f_next(&local_ierr);                                           \
        g_in_wrap--;                                                   \
        if (ierr) *ierr = local_ierr;                                  \
        if (local_ierr == MPI_SUCCESS) {                               \
            tracker_init();                                            \
            f_check_int_abi();                                         \
        }                                                              \
    }
F_INIT(_)
F_INIT(_f08_)

#define F_INIT_THREAD(SUF)                                                                       \
    void mpi_init_thread##SUF(MPI_Fint *req, MPI_Fint *prov, MPI_Fint *ierr) {                   \
        F_TARGET(init_thread, SUF)                                                               \
        if (g_in_wrap > 0) { f_next(req, prov, ierr); return; }                                  \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(req, prov, &local_ierr);                                                          \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS) {                                                         \
            tracker_init();                                                                      \
            f_check_int_abi();                                                                   \
        }                                                                                        \
    }
F_INIT_THREAD(_)
F_INIT_THREAD(_f08_)

#define F_FINALIZE(SUF)                                                \
    void mpi_finalize##SUF(MPI_Fint *ierr) {                           \
        F_TARGET(finalize, SUF)                                        \
        if (g_in_wrap > 0) { f_next(ierr); return; }                   \
        set_blocked("MPI_Finalize");                                   \
        g_in_wrap++;                                                   \
        f_next(ierr);                                                  \
        g_in_wrap--;                                                   \
    }
F_FINALIZE(_)
F_FINALIZE(_f08_)

/* Communicator constructors & helpers (`use mpi` / `mpif.h` and `use mpi_f08`, WI-017 / WI-099). */
#define F_NEWCOMM(BASE, SUF, PARAMS, ARGS, OUT, CART)                                            \
    void mpi_##BASE##SUF PARAMS {                                                                \
        F_TARGET(BASE, SUF)                                                                      \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        if (g_in_wrap > 0) {                                                                     \
            f_next ARGS;                                                                         \
            if (ierr) *ierr = local_ierr;                                                        \
            return;                                                                              \
        }                                                                                        \
        g_in_wrap++;                                                                             \
        f_next ARGS;                                                                             \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS) f_track((OUT), (CART));                                   \
    }
#define F_NEWCOMM_PAIR(BASE, PARAMS, ARGS, OUT, CART) \
    F_NEWCOMM(BASE, _, PARAMS, ARGS, OUT, CART)       \
    F_NEWCOMM(BASE, _f08_, PARAMS, ARGS, OUT, CART)

F_NEWCOMM_PAIR(comm_dup, (MPI_Fint *c, MPI_Fint *n, MPI_Fint *ierr), (c, n, &local_ierr), n, 0)
F_NEWCOMM_PAIR(comm_split,
               (MPI_Fint *c, MPI_Fint *color, MPI_Fint *key, MPI_Fint *n, MPI_Fint *ierr),
               (c, color, key, n, &local_ierr), n, 0)
F_NEWCOMM_PAIR(comm_split_type,
               (MPI_Fint *c, MPI_Fint *stype, MPI_Fint *key, MPI_Fint *finfo, MPI_Fint *n,
                MPI_Fint *ierr),
               (c, stype, key, finfo, n, &local_ierr), n, 0)
F_NEWCOMM_PAIR(comm_create, (MPI_Fint *c, MPI_Fint *g, MPI_Fint *n, MPI_Fint *ierr),
               (c, g, n, &local_ierr), n, 0)
F_NEWCOMM_PAIR(comm_create_group,
               (MPI_Fint *c, MPI_Fint *g, MPI_Fint *tag, MPI_Fint *n, MPI_Fint *ierr),
               (c, g, tag, n, &local_ierr), n, 0)
F_NEWCOMM_PAIR(cart_create,
               (MPI_Fint *c, MPI_Fint *nd, MPI_Fint *dims, MPI_Fint *per, MPI_Fint *reorder,
                MPI_Fint *n, MPI_Fint *ierr),
               (c, nd, dims, per, reorder, n, &local_ierr), n, 1)
F_NEWCOMM_PAIR(cart_sub, (MPI_Fint *c, MPI_Fint *remain, MPI_Fint *n, MPI_Fint *ierr),
               (c, remain, n, &local_ierr), n, 1)

#define F_COMM_SET_ERRHANDLER(SUF)                                                               \
    void mpi_comm_set_errhandler##SUF(MPI_Fint *c, MPI_Fint *eh, MPI_Fint *ierr) {               \
        F_TARGET(comm_set_errhandler, SUF)                                                       \
        if (g_in_wrap > 0) { f_next(c, eh, ierr); return; }                                      \
        if (g_errh != MPI_ERRHANDLER_NULL && eh && MPI_Errhandler_f2c(*eh) == MPI_ERRORS_ARE_FATAL) { \
            g_in_wrap++;                                                                         \
            int rc = PMPI_Comm_set_errhandler(MPI_Comm_f2c(*c), g_errh);                         \
            g_in_wrap--;                                                                         \
            if (ierr) *ierr = (MPI_Fint)rc;                                                      \
            return;                                                                              \
        }                                                                                        \
        g_in_wrap++;                                                                             \
        f_next(c, eh, ierr);                                                                     \
        g_in_wrap--;                                                                             \
    }
F_COMM_SET_ERRHANDLER(_)
F_COMM_SET_ERRHANDLER(_f08_)

#define F_COMM_SET_NAME(SUF)                                                                     \
    void mpi_comm_set_name##SUF(MPI_Fint *c, char *name, MPI_Fint *ierr, size_t name_len) {      \
        F_TARGET(comm_set_name, SUF)                                                             \
        if (g_in_wrap > 0) { f_next(c, name, ierr, name_len); return; }                          \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(c, name, &local_ierr, name_len);                                                  \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr != MPI_SUCCESS || !g_shm || !c) return;                                   \
        char buf[MPI_MAX_OBJECT_NAME];                                                           \
        f_copy_trimmed_string(buf, sizeof buf, name, name_len);                                  \
        int slot = comm_slot(MPI_Comm_f2c(*c));                                                  \
        if (slot >= 0 && !g_shm->comms[slot].is_world) {                                         \
            w_begin();                                                                           \
            snprintf(g_shm->comms[slot].name, sizeof g_shm->comms[slot].name, "%s", buf);        \
            w_end();                                                                             \
        }                                                                                        \
    }
F_COMM_SET_NAME(_)
F_COMM_SET_NAME(_f08_)

/* One-sided RMA Fortran bindings (WI-099). */
#define F_WIN_CREATE(SUF, IS_TS)                                                                 \
    void mpi_win_create##SUF(void *base, MPI_Aint *size, MPI_Fint *disp, MPI_Fint *finfo,        \
                             MPI_Fint *fc, MPI_Fint *fwin, MPI_Fint *ierr) {                     \
        F_TARGET(win_create, SUF)                                                                \
        if (g_in_wrap > 0) { f_next(base, size, disp, finfo, fc, fwin, ierr); return; }          \
        void *real_base = ((IS_TS) && base) ? *(void **)base : base;                             \
        MPI_Aint sz = size ? *size : 0;                                                          \
        if (argcheck_on() && real_base == NULL && sz > 0)                                        \
            arg_fault("MPI_Win_create", "NULL base with window size %ld", (long)sz);             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(base, size, disp, finfo, fc, fwin, &local_ierr);                                  \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && fwin && fc) {                                           \
            MPI_Win cw = MPI_Win_f2c(*fwin);                                                     \
            win_register(real_base, sz, disp ? (int)(*disp) : 1, MPI_Comm_f2c(*fc), &cw);        \
        }                                                                                        \
    }
F_WIN_CREATE(_, 0)
F_WIN_CREATE(_f08_, 0)
F_WIN_CREATE(_f08ts_, 1)

/* `use mpi` with a TYPE(C_PTR) baseptr is routed by Open MPI to `mpi_win_allocate_cptr_` (and
 * `mpi_win_allocate_shared_cptr_`); the shared and dynamic forms were not wrapped (PR 17 review). */
#define F_WIN_ALLOCATE_AS(BASE, SUF)                                                             \
    void mpi_##BASE##SUF(MPI_Aint *size, MPI_Fint *disp, MPI_Fint *finfo, MPI_Fint *fc,          \
                         void **baseptr, MPI_Fint *fwin, MPI_Fint *ierr) {                       \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) { f_next(size, disp, finfo, fc, baseptr, fwin, ierr); return; }       \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(size, disp, finfo, fc, baseptr, fwin, &local_ierr);                               \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && fwin && fc) {                                           \
            MPI_Win cw = MPI_Win_f2c(*fwin);                                                     \
            void *bp = baseptr ? *baseptr : NULL;                                                \
            win_register(bp, size ? *size : 0, disp ? (int)(*disp) : 1, MPI_Comm_f2c(*fc), &cw); \
        }                                                                                        \
    }
#define F_WIN_ALLOCATE(SUF) F_WIN_ALLOCATE_AS(win_allocate, SUF)
F_WIN_ALLOCATE(_)
F_WIN_ALLOCATE(_f08_)
F_WIN_ALLOCATE_AS(win_allocate_cptr, _)
F_WIN_ALLOCATE_AS(win_allocate_shared, _)
F_WIN_ALLOCATE_AS(win_allocate_shared, _f08_)
F_WIN_ALLOCATE_AS(win_allocate_shared_cptr, _)

#define F_WIN_CREATE_DYNAMIC(SUF)                                                                \
    void mpi_win_create_dynamic##SUF(MPI_Fint *finfo, MPI_Fint *fc, MPI_Fint *fwin,              \
                                     MPI_Fint *ierr) {                                           \
        F_TARGET(win_create_dynamic, SUF)                                                        \
        if (g_in_wrap > 0) { f_next(finfo, fc, fwin, ierr); return; }                            \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(finfo, fc, fwin, &local_ierr);                                                    \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && fwin && fc) {                                           \
            MPI_Win cw = MPI_Win_f2c(*fwin);                                                     \
            win_register(NULL, 0, 1, MPI_Comm_f2c(*fc), &cw);                                    \
        }                                                                                        \
    }
F_WIN_CREATE_DYNAMIC(_)
F_WIN_CREATE_DYNAMIC(_f08_)

#define F_WIN_FREE(SUF)                                                                          \
    void mpi_win_free##SUF(MPI_Fint *fwin, MPI_Fint *ierr) {                                     \
        F_TARGET(win_free, SUF)                                                                  \
        if (g_in_wrap > 0) { f_next(fwin, ierr); return; }                                       \
        MPI_Win cw = fwin ? MPI_Win_f2c(*fwin) : MPI_WIN_NULL;                                   \
        mqt_win *m = fwin ? win_find(&cw) : NULL;                                                \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(fwin, &local_ierr);                                                               \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (m && local_ierr == MPI_SUCCESS) {                                                    \
            w_begin();                                                                           \
            m->live = 0;                                                                         \
            w_end();                                                                             \
        }                                                                                        \
    }
F_WIN_FREE(_)
F_WIN_FREE(_f08_)

#define F_WIN_SET_NAME(SUF)                                                                      \
    void mpi_win_set_name##SUF(MPI_Fint *fwin, char *name, MPI_Fint *ierr, size_t name_len) {    \
        F_TARGET(win_set_name, SUF)                                                              \
        if (g_in_wrap > 0) { f_next(fwin, name, ierr, name_len); return; }                       \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(fwin, name, &local_ierr, name_len);                                               \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr != MPI_SUCCESS || !g_shm || !fwin) return;                                \
        MPI_Win cw = MPI_Win_f2c(*fwin);                                                         \
        mqt_win *m = win_find(&cw);                                                              \
        if (m) {                                                                                 \
            char buf[MPI_MAX_OBJECT_NAME];                                                       \
            f_copy_trimmed_string(buf, sizeof buf, name, name_len);                              \
            w_begin();                                                                           \
            snprintf(m->name, sizeof m->name, "%s", buf);                                        \
            w_end();                                                                             \
        }                                                                                        \
    }
F_WIN_SET_NAME(_)
F_WIN_SET_NAME(_f08_)

#define F_RMA_RW(BASE, CNAME, BUFTYPE, SUF)                                                      \
    void mpi_##BASE##SUF(BUFTYPE obuf, MPI_Fint *ocount, MPI_Fint *fodt, MPI_Fint *target,       \
                         MPI_Aint *disp, MPI_Fint *tcount, MPI_Fint *ftdt, MPI_Fint *fwin,       \
                         MPI_Fint *ierr) {                                                       \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) {                                                                     \
            f_next(obuf, ocount, fodt, target, disp, tcount, ftdt, fwin, ierr);                  \
            return;                                                                              \
        }                                                                                        \
        if (target && fwin) check_win_target(CNAME, (int)(*target), MPI_Win_f2c(*fwin));         \
        if (fodt) check_dtype(CNAME, MPI_Type_f2c(*fodt));                                       \
        if (ftdt) check_dtype(CNAME, MPI_Type_f2c(*ftdt));                                       \
        g_in_wrap++;                                                                             \
        f_next(obuf, ocount, fodt, target, disp, tcount, ftdt, fwin, ierr);                      \
        g_in_wrap--;                                                                             \
    }
#define F_RMA_RW_TRIPLE(BASE, CNAME, BUFTYPE) \
    F_RMA_RW(BASE, CNAME, BUFTYPE, _)         \
    F_RMA_RW(BASE, CNAME, BUFTYPE, _f08_)     \
    F_RMA_RW(BASE, CNAME, BUFTYPE, _f08ts_)

F_RMA_RW_TRIPLE(get, "MPI_Get", void *)
F_RMA_RW_TRIPLE(put, "MPI_Put", const void *)

#define F_ACCUMULATE(SUF)                                                                        \
    void mpi_accumulate##SUF(const void *obuf, MPI_Fint *ocount, MPI_Fint *fodt,                 \
                             MPI_Fint *target, MPI_Aint *disp, MPI_Fint *tcount, MPI_Fint *ftdt, \
                             MPI_Fint *fop, MPI_Fint *fwin, MPI_Fint *ierr) {                    \
        F_TARGET(accumulate, SUF)                                                                \
        if (g_in_wrap > 0) {                                                                     \
            f_next(obuf, ocount, fodt, target, disp, tcount, ftdt, fop, fwin, ierr);             \
            return;                                                                              \
        }                                                                                        \
        if (target && fwin) check_win_target("MPI_Accumulate", (int)(*target), MPI_Win_f2c(*fwin)); \
        if (fodt) check_dtype("MPI_Accumulate", MPI_Type_f2c(*fodt));                            \
        if (ftdt) check_dtype("MPI_Accumulate", MPI_Type_f2c(*ftdt));                            \
        g_in_wrap++;                                                                             \
        f_next(obuf, ocount, fodt, target, disp, tcount, ftdt, fop, fwin, ierr);                 \
        g_in_wrap--;                                                                             \
    }
F_ACCUMULATE(_)
F_ACCUMULATE(_f08_)
F_ACCUMULATE(_f08ts_)

#define F_BLOCKING_SEND(BASE, CNAME, MODE, SUF)                                                  \
    void mpi_##BASE##SUF(const void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *dest,        \
                         MPI_Fint *tag, MPI_Fint *fcomm, MPI_Fint *ierr) {                       \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) { f_next(buf, count, fdt, dest, tag, fcomm, ierr); return; }          \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        MPI_Datatype dt = MPI_Type_f2c(*fdt);                                                    \
        set_blocked(CNAME);                                                                      \
        int idx = op_add_ra(K_SEND, MODE, (int)(*dest), (int)(*tag), c, (int)(*count), dt, 1,    \
                            W_ALL, __builtin_return_address(0));                                 \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, dest, tag, fcomm, ierr);                                         \
        g_in_wrap--;                                                                             \
        op_done(idx, NULL);                                                                      \
        set_blocked("");                                                                         \
    }
#define F_BLOCKING_SEND_PAIR(BASE, CNAME, MODE) \
    F_BLOCKING_SEND(BASE, CNAME, MODE, _)       \
    F_BLOCKING_SEND(BASE, CNAME, MODE, _f08_)   \
    F_BLOCKING_SEND(BASE, CNAME, MODE, _f08ts_)

F_BLOCKING_SEND_PAIR(send, "MPI_Send", M_STD)
F_BLOCKING_SEND_PAIR(ssend, "MPI_Ssend", M_SYNC)
F_BLOCKING_SEND_PAIR(bsend, "MPI_Bsend", M_BUF)
F_BLOCKING_SEND_PAIR(rsend, "MPI_Rsend", M_READY)

#define F_RECV(SUF, IS_F08)                                                                      \
    void mpi_recv##SUF(void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *src, MPI_Fint *tag,  \
                       MPI_Fint *fcomm, void *fstatus, MPI_Fint *ierr) {                         \
        F_TARGET(recv, SUF)                                                                      \
        if (g_in_wrap > 0) {                                                                     \
            f_next(buf, count, fdt, src, tag, fcomm, fstatus, ierr);                             \
            return;                                                                              \
        }                                                                                        \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        MPI_Datatype dt = MPI_Type_f2c(*fdt);                                                    \
        set_blocked("MPI_Recv");                                                                 \
        int idx = op_add_ra(K_RECV, M_STD, (int)(*src), (int)(*tag), c, (int)(*count), dt, 1,    \
                            W_ALL, __builtin_return_address(0));                                 \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, src, tag, fcomm, used_fst, &local_ierr);                         \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        MPI_Status c_st;                                                                         \
        int ok = (local_ierr == MPI_SUCCESS && f_status_to_c(used_fst, (IS_F08), &c_st));        \
        op_done(idx, ok ? &c_st : NULL);                                                         \
        set_blocked("");                                                                         \
    }
F_RECV(_, 0)
F_RECV(_f08_, 1)
F_RECV(_f08ts_, 1)

#define F_SENDRECV(SUF, IS_F08)                                                                  \
    void mpi_sendrecv##SUF(const void *sbuf, MPI_Fint *scount, MPI_Fint *fsdt, MPI_Fint *dest,   \
                           MPI_Fint *stag, void *rbuf, MPI_Fint *rcount, MPI_Fint *frdt,         \
                           MPI_Fint *src, MPI_Fint *rtag, MPI_Fint *fcomm, void *fstatus,        \
                           MPI_Fint *ierr) {                                                     \
        F_TARGET(sendrecv, SUF)                                                                  \
        if (g_in_wrap > 0) {                                                                     \
            f_next(sbuf, scount, fsdt, dest, stag, rbuf, rcount, frdt, src, rtag,                \
                   fcomm, fstatus, ierr);                                                        \
            return;                                                                              \
        }                                                                                        \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        MPI_Datatype sdt = MPI_Type_f2c(*fsdt);                                                  \
        MPI_Datatype rdt = MPI_Type_f2c(*frdt);                                                  \
        void *ra = __builtin_return_address(0);                                                  \
        set_blocked("MPI_Sendrecv");                                                             \
        int si = op_add_ra(K_SEND, M_STD, (int)(*dest), (int)(*stag), c, (int)(*scount), sdt, 1, \
                           W_ALL, ra);                                                           \
        int ri = op_add_ra(K_RECV, M_STD, (int)(*src), (int)(*rtag), c, (int)(*rcount), rdt, 1,  \
                           W_ALL, ra);                                                           \
        g_in_wrap++;                                                                             \
        f_next(sbuf, scount, fsdt, dest, stag, rbuf, rcount, frdt, src, rtag, fcomm,             \
               used_fst, &local_ierr);                                                           \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        MPI_Status c_st;                                                                         \
        int ok = (local_ierr == MPI_SUCCESS && f_status_to_c(used_fst, (IS_F08), &c_st));        \
        op_done(si, NULL);                                                                       \
        op_done(ri, ok ? &c_st : NULL);                                                          \
        set_blocked("");                                                                         \
    }
F_SENDRECV(_, 0)
F_SENDRECV(_f08_, 1)
F_SENDRECV(_f08ts_, 1)

#define F_SENDRECV_REPLACE(SUF, IS_F08)                                                          \
    void mpi_sendrecv_replace##SUF(void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *dest,    \
                                   MPI_Fint *stag, MPI_Fint *src, MPI_Fint *rtag,                \
                                   MPI_Fint *fcomm, void *fstatus, MPI_Fint *ierr) {             \
        F_TARGET(sendrecv_replace, SUF)                                                          \
        if (g_in_wrap > 0) {                                                                     \
            f_next(buf, count, fdt, dest, stag, src, rtag, fcomm, fstatus, ierr);                \
            return;                                                                              \
        }                                                                                        \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        MPI_Datatype dt = MPI_Type_f2c(*fdt);                                                    \
        void *ra = __builtin_return_address(0);                                                  \
        set_blocked("MPI_Sendrecv_replace");                                                     \
        int si = op_add_ra(K_SEND, M_STD, (int)(*dest), (int)(*stag), c, (int)(*count), dt, 1,   \
                           W_ALL, ra);                                                           \
        int ri = op_add_ra(K_RECV, M_STD, (int)(*src), (int)(*rtag), c, (int)(*count), dt, 1,    \
                           W_ALL, ra);                                                           \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, dest, stag, src, rtag, fcomm, used_fst, &local_ierr);            \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        MPI_Status c_st;                                                                         \
        int ok = (local_ierr == MPI_SUCCESS && f_status_to_c(used_fst, (IS_F08), &c_st));        \
        op_done(si, NULL);                                                                       \
        op_done(ri, ok ? &c_st : NULL);                                                          \
        set_blocked("");                                                                         \
    }
F_SENDRECV_REPLACE(_, 0)
F_SENDRECV_REPLACE(_f08_, 1)
F_SENDRECV_REPLACE(_f08ts_, 1)

#define F_PROBE(SUF)                                                                             \
    void mpi_probe##SUF(MPI_Fint *src, MPI_Fint *tag, MPI_Fint *fcomm, void *fstatus,            \
                        MPI_Fint *ierr) {                                                        \
        F_TARGET(probe, SUF)                                                                     \
        if (g_in_wrap > 0) { f_next(src, tag, fcomm, fstatus, ierr); return; }                   \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        set_blocked("MPI_Probe");                                                                \
        int idx = op_add_ra(K_RECV, M_PROBE, (int)(*src), (int)(*tag), c, 0, MPI_DATATYPE_NULL,  \
                            1, W_ALL, __builtin_return_address(0));                              \
        g_in_wrap++;                                                                             \
        f_next(src, tag, fcomm, used_fst, &local_ierr);                                          \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        op_done(idx, NULL);                                                                      \
        set_blocked("");                                                                         \
    }
F_PROBE(_)
F_PROBE(_f08_)

#define F_NB_SEND(BASE, MODE, SUF)                                                               \
    void mpi_##BASE##SUF(const void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *dest,        \
                         MPI_Fint *tag, MPI_Fint *fcomm, MPI_Fint *freq, MPI_Fint *ierr) {       \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) {                                                                     \
            f_next(buf, count, fdt, dest, tag, fcomm, freq, ierr);                               \
            return;                                                                              \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        MPI_Datatype dt = MPI_Type_f2c(*fdt);                                                    \
        int idx = op_add_ra(K_SEND, MODE, (int)(*dest), (int)(*tag), c, (int)(*count), dt, 0,    \
                            W_NONE, __builtin_return_address(0));                                \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, dest, tag, fcomm, freq, &local_ierr);                            \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && freq) {                                                 \
            MPI_Request cr = MPI_Request_f2c(*freq);                                             \
            op_set_req(idx, &cr);                                                                \
        } else {                                                                                 \
            op_done(idx, NULL);                                                                  \
        }                                                                                        \
    }
#define F_NB_SEND_PAIR(BASE, MODE) \
    F_NB_SEND(BASE, MODE, _)       \
    F_NB_SEND(BASE, MODE, _f08_)   \
    F_NB_SEND(BASE, MODE, _f08ts_)

F_NB_SEND_PAIR(isend, M_STD)
F_NB_SEND_PAIR(issend, M_SYNC)
F_NB_SEND_PAIR(ibsend, M_BUF)
F_NB_SEND_PAIR(irsend, M_READY)

#define F_IRECV(SUF)                                                                             \
    void mpi_irecv##SUF(void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *src, MPI_Fint *tag, \
                        MPI_Fint *fcomm, MPI_Fint *freq, MPI_Fint *ierr) {                       \
        F_TARGET(irecv, SUF)                                                                     \
        if (g_in_wrap > 0) {                                                                     \
            f_next(buf, count, fdt, src, tag, fcomm, freq, ierr);                                \
            return;                                                                              \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        MPI_Comm c = MPI_Comm_f2c(*fcomm);                                                       \
        MPI_Datatype dt = MPI_Type_f2c(*fdt);                                                    \
        int idx = op_add_ra(K_RECV, M_STD, (int)(*src), (int)(*tag), c, (int)(*count), dt, 0,    \
                            W_NONE, __builtin_return_address(0));                                \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, src, tag, fcomm, freq, &local_ierr);                             \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && freq) {                                                 \
            MPI_Request cr = MPI_Request_f2c(*freq);                                             \
            op_set_req(idx, &cr);                                                                \
        } else {                                                                                 \
            op_done(idx, NULL);                                                                  \
        }                                                                                        \
    }
F_IRECV(_)
F_IRECV(_f08_)
F_IRECV(_f08ts_)

/* Persistent request Fortran bindings (WI-099). */
#define F_PERSIST_SEND_INIT(BASE, MODE, SUF)                                                     \
    void mpi_##BASE##SUF(const void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *dest,        \
                         MPI_Fint *tag, MPI_Fint *fcomm, MPI_Fint *freq, MPI_Fint *ierr) {       \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) {                                                                     \
            f_next(buf, count, fdt, dest, tag, fcomm, freq, ierr);                               \
            return;                                                                              \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, dest, tag, fcomm, freq, &local_ierr);                            \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && freq) {                                                 \
            MPI_Request cr = MPI_Request_f2c(*freq);                                             \
            persist_add(&cr, K_SEND, MODE, (int)(*dest), (int)(*tag), MPI_Comm_f2c(*fcomm),      \
                        (int)(*count), MPI_Type_f2c(*fdt), __builtin_return_address(0));         \
        }                                                                                        \
    }
#define F_PERSIST_SEND_INIT_TRIPLE(BASE, MODE) \
    F_PERSIST_SEND_INIT(BASE, MODE, _)         \
    F_PERSIST_SEND_INIT(BASE, MODE, _f08_)     \
    F_PERSIST_SEND_INIT(BASE, MODE, _f08ts_)

F_PERSIST_SEND_INIT_TRIPLE(send_init, M_STD)
F_PERSIST_SEND_INIT_TRIPLE(ssend_init, M_SYNC)
F_PERSIST_SEND_INIT_TRIPLE(bsend_init, M_BUF)
F_PERSIST_SEND_INIT_TRIPLE(rsend_init, M_READY)

#define F_PERSIST_RECV_INIT(SUF)                                                                 \
    void mpi_recv_init##SUF(void *buf, MPI_Fint *count, MPI_Fint *fdt, MPI_Fint *src,            \
                            MPI_Fint *tag, MPI_Fint *fcomm, MPI_Fint *freq, MPI_Fint *ierr) {    \
        F_TARGET(recv_init, SUF)                                                                 \
        if (g_in_wrap > 0) {                                                                     \
            f_next(buf, count, fdt, src, tag, fcomm, freq, ierr);                                \
            return;                                                                              \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(buf, count, fdt, src, tag, fcomm, freq, &local_ierr);                             \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && freq) {                                                 \
            MPI_Request cr = MPI_Request_f2c(*freq);                                             \
            persist_add(&cr, K_RECV, M_STD, (int)(*src), (int)(*tag), MPI_Comm_f2c(*fcomm),      \
                        (int)(*count), MPI_Type_f2c(*fdt), __builtin_return_address(0));         \
        }                                                                                        \
    }
F_PERSIST_RECV_INIT(_)
F_PERSIST_RECV_INIT(_f08_)
F_PERSIST_RECV_INIT(_f08ts_)

#define F_START(SUF)                                                                             \
    void mpi_start##SUF(MPI_Fint *freq, MPI_Fint *ierr) {                                        \
        F_TARGET(start, SUF)                                                                     \
        if (g_in_wrap > 0) { f_next(freq, ierr); return; }                                       \
        MPI_Request cr = freq ? MPI_Request_f2c(*freq) : MPI_REQUEST_NULL;                       \
        int idx = freq ? persist_start_op(&cr, __builtin_return_address(0)) : -1;                \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(freq, &local_ierr);                                                               \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr != MPI_SUCCESS) op_done(idx, NULL);                                       \
    }
F_START(_)
F_START(_f08_)

#define F_STARTALL(SUF)                                                                          \
    void mpi_startall##SUF(MPI_Fint *fn, MPI_Fint *freqs, MPI_Fint *ierr) {                      \
        F_TARGET(startall, SUF)                                                                  \
        if (g_in_wrap > 0) { f_next(fn, freqs, ierr); return; }                                  \
        int n = fn ? (int)(*fn) : 0;                                                             \
        int *idxs = (n > 0 && freqs) ? malloc(sizeof(int) * (size_t)n) : NULL;                   \
        void *ra = __builtin_return_address(0);                                                  \
        if (idxs) {                                                                              \
            for (int i = 0; i < n; i++) {                                                        \
                MPI_Request cr = MPI_Request_f2c(freqs[i]);                                      \
                idxs[i] = persist_start_op(&cr, ra);                                             \
            }                                                                                    \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, &local_ierr);                                                          \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (idxs) {                                                                              \
            if (local_ierr != MPI_SUCCESS) {                                                     \
                for (int i = 0; i < n; i++) op_done(idxs[i], NULL);                              \
            }                                                                                    \
            free(idxs);                                                                          \
        }                                                                                        \
    }
F_STARTALL(_)
F_STARTALL(_f08_)

#define F_WAIT(SUF, IS_F08)                                                                      \
    void mpi_wait##SUF(MPI_Fint *freq, void *fstatus, MPI_Fint *ierr) {                          \
        F_TARGET(wait, SUF)                                                                      \
        if (g_in_wrap > 0) { f_next(freq, fstatus, ierr); return; }                              \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t bits = freq ? f_req_bits(*freq) : 0;                                            \
        set_blocked("MPI_Wait");                                                                 \
        if (freq) f_mark_wait(freq, 1, W_ALL);                                                   \
        g_in_wrap++;                                                                             \
        f_next(freq, used_fst, &local_ierr);                                                     \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        MPI_Status c_st;                                                                         \
        int ok = (local_ierr == MPI_SUCCESS && f_status_to_c(used_fst, (IS_F08), &c_st));        \
        complete_bits(bits, ok ? &c_st : NULL);                                                  \
        clear_wait();                                                                            \
        set_blocked("");                                                                         \
    }
F_WAIT(_, 0)
F_WAIT(_f08_, 1)

#define F_WAITALL(SUF, IS_F08)                                                                   \
    void mpi_waitall##SUF(MPI_Fint *fn, MPI_Fint *freqs, void *fstatuses, MPI_Fint *ierr) {      \
        F_TARGET(waitall, SUF)                                                                   \
        if (g_in_wrap > 0) { f_next(fn, freqs, fstatuses, ierr); return; }                       \
        int n = fn ? (int)(*fn) : 0;                                                             \
        size_t stride_b = f_status_bytes(IS_F08);                                                \
        void *own = NULL;                                                                        \
        void *used_sts = fstatuses;                                                              \
        if (n > 0 && stride_b > 0 && f_statuses_is_ignored(fstatuses)) {                         \
            own = calloc((size_t)n, stride_b);                                                   \
            if (own) used_sts = own;                                                             \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t *bits = f_snapshot(freqs, n);                                                   \
        set_blocked("MPI_Waitall");                                                              \
        f_mark_wait(freqs, n, W_ALL);                                                            \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, used_sts, &local_ierr);                                                \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        int has_st = (local_ierr == MPI_SUCCESS && !f_statuses_is_ignored(used_sts));            \
        if (bits) {                                                                              \
            for (int i = 0; i < n; i++) {                                                        \
                MPI_Status c_st;                                                                 \
                int ok = has_st && stride_b > 0 &&                                               \
                         f_status_to_c((const char *)used_sts + (size_t)i * stride_b, (IS_F08),  \
                                       &c_st);                                                   \
                complete_bits(bits[i], ok ? &c_st : NULL);                                       \
            }                                                                                    \
            free(bits);                                                                          \
        }                                                                                        \
        free(own);                                                                               \
        clear_wait();                                                                            \
        set_blocked("");                                                                         \
    }
F_WAITALL(_, 0)
F_WAITALL(_f08_, 1)

#define F_WAITANY(SUF, IS_F08)                                                                   \
    void mpi_waitany##SUF(MPI_Fint *fn, MPI_Fint *freqs, MPI_Fint *findex, void *fstatus,        \
                          MPI_Fint *ierr) {                                                      \
        F_TARGET(waitany, SUF)                                                                   \
        if (g_in_wrap > 0) { f_next(fn, freqs, findex, fstatus, ierr); return; }                 \
        int n = fn ? (int)(*fn) : 0;                                                             \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t *bits = f_snapshot(freqs, n);                                                   \
        set_blocked("MPI_Waitany");                                                              \
        f_mark_wait(freqs, n, W_ANY);                                                            \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, findex, used_fst, &local_ierr);                                        \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (bits && local_ierr == MPI_SUCCESS && findex && *findex != MPI_UNDEFINED &&           \
            *findex >= 1 && *findex <= n) {                                                      \
            MPI_Status c_st;                                                                     \
            int ok = f_status_to_c(used_fst, (IS_F08), &c_st);                                   \
            complete_bits(bits[*findex - 1], ok ? &c_st : NULL);                                 \
        }                                                                                        \
        free(bits);                                                                              \
        clear_wait();                                                                            \
        set_blocked("");                                                                         \
    }
F_WAITANY(_, 0)
F_WAITANY(_f08_, 1)

#define F_WAITSOME(SUF, IS_F08)                                                                  \
    void mpi_waitsome##SUF(MPI_Fint *fn, MPI_Fint *freqs, MPI_Fint *foutcount,                   \
                           MPI_Fint *findices, void *fstatuses, MPI_Fint *ierr) {                \
        F_TARGET(waitsome, SUF)                                                                  \
        if (g_in_wrap > 0) {                                                                     \
            f_next(fn, freqs, foutcount, findices, fstatuses, ierr);                             \
            return;                                                                              \
        }                                                                                        \
        int n = fn ? (int)(*fn) : 0;                                                             \
        size_t stride_b = f_status_bytes(IS_F08);                                                \
        void *own = NULL;                                                                        \
        void *used_sts = fstatuses;                                                              \
        if (n > 0 && stride_b > 0 && f_statuses_is_ignored(fstatuses)) {                         \
            own = calloc((size_t)n, stride_b);                                                   \
            if (own) used_sts = own;                                                             \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t *bits = f_snapshot(freqs, n);                                                   \
        set_blocked("MPI_Waitsome");                                                             \
        f_mark_wait(freqs, n, W_ANY);                                                            \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, foutcount, findices, used_sts, &local_ierr);                           \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        int has_st = (local_ierr == MPI_SUCCESS && !f_statuses_is_ignored(used_sts));            \
        if (bits && local_ierr == MPI_SUCCESS && foutcount && *foutcount != MPI_UNDEFINED) {     \
            for (int k = 0; k < *foutcount; k++) {                                               \
                int idx1 = (int)findices[k];                                                     \
                if (idx1 >= 1 && idx1 <= n) {                                                    \
                    MPI_Status c_st;                                                             \
                    int ok = has_st && stride_b > 0 &&                                           \
                             f_status_to_c((const char *)used_sts + (size_t)k * stride_b,        \
                                           (IS_F08), &c_st);                                     \
                    complete_bits(bits[idx1 - 1], ok ? &c_st : NULL);                            \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
        free(bits);                                                                              \
        free(own);                                                                               \
        clear_wait();                                                                            \
        set_blocked("");                                                                         \
    }
F_WAITSOME(_, 0)
F_WAITSOME(_f08_, 1)

#define F_MPI_TEST(SUF, IS_F08)                                                                  \
    void mpi_test##SUF(MPI_Fint *freq, MPI_Fint *flag, void *fstatus, MPI_Fint *ierr) {          \
        F_TARGET(test, SUF)                                                                      \
        if (g_in_wrap > 0) { f_next(freq, flag, fstatus, ierr); return; }                        \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t bits = freq ? f_req_bits(*freq) : 0;                                            \
        g_in_wrap++;                                                                             \
        f_next(freq, flag, used_fst, &local_ierr);                                               \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && flag && *flag != 0) {                                   \
            MPI_Status c_st;                                                                     \
            int ok = f_status_to_c(used_fst, (IS_F08), &c_st);                                   \
            complete_bits(bits, ok ? &c_st : NULL);                                              \
        }                                                                                        \
    }
F_MPI_TEST(_, 0)
F_MPI_TEST(_f08_, 1)

#define F_TESTALL(SUF, IS_F08)                                                                   \
    void mpi_testall##SUF(MPI_Fint *fn, MPI_Fint *freqs, MPI_Fint *flag, void *fstatuses,        \
                          MPI_Fint *ierr) {                                                      \
        F_TARGET(testall, SUF)                                                                   \
        if (g_in_wrap > 0) { f_next(fn, freqs, flag, fstatuses, ierr); return; }                 \
        int n = fn ? (int)(*fn) : 0;                                                             \
        size_t stride_b = f_status_bytes(IS_F08);                                                \
        void *own = NULL;                                                                        \
        void *used_sts = fstatuses;                                                              \
        if (n > 0 && stride_b > 0 && f_statuses_is_ignored(fstatuses)) {                         \
            own = calloc((size_t)n, stride_b);                                                   \
            if (own) used_sts = own;                                                             \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t *bits = f_snapshot(freqs, n);                                                   \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, flag, used_sts, &local_ierr);                                          \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        int has_st = (local_ierr == MPI_SUCCESS && !f_statuses_is_ignored(used_sts));            \
        if (bits && local_ierr == MPI_SUCCESS && flag && *flag != 0) {                           \
            for (int i = 0; i < n; i++) {                                                        \
                MPI_Status c_st;                                                                 \
                int ok = has_st && stride_b > 0 &&                                               \
                         f_status_to_c((const char *)used_sts + (size_t)i * stride_b, (IS_F08),  \
                                       &c_st);                                                   \
                complete_bits(bits[i], ok ? &c_st : NULL);                                       \
            }                                                                                    \
        }                                                                                        \
        free(bits);                                                                              \
        free(own);                                                                               \
    }
F_TESTALL(_, 0)
F_TESTALL(_f08_, 1)

#define F_TESTANY(SUF, IS_F08)                                                                   \
    void mpi_testany##SUF(MPI_Fint *fn, MPI_Fint *freqs, MPI_Fint *findex, MPI_Fint *flag,       \
                          void *fstatus, MPI_Fint *ierr) {                                       \
        F_TARGET(testany, SUF)                                                                   \
        if (g_in_wrap > 0) {                                                                     \
            f_next(fn, freqs, findex, flag, fstatus, ierr);                                      \
            return;                                                                              \
        }                                                                                        \
        int n = fn ? (int)(*fn) : 0;                                                             \
        uint64_t local_fst[32] = {0};                                                            \
        void *used_fst = f_status_is_ignored(fstatus) ? (void *)local_fst : fstatus;             \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t *bits = f_snapshot(freqs, n);                                                   \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, findex, flag, used_fst, &local_ierr);                                  \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (bits && local_ierr == MPI_SUCCESS && flag && *flag != 0 && findex &&                 \
            *findex != MPI_UNDEFINED && *findex >= 1 && *findex <= n) {                          \
            MPI_Status c_st;                                                                     \
            int ok = f_status_to_c(used_fst, (IS_F08), &c_st);                                   \
            complete_bits(bits[*findex - 1], ok ? &c_st : NULL);                                 \
        }                                                                                        \
        free(bits);                                                                              \
    }
F_TESTANY(_, 0)
F_TESTANY(_f08_, 1)

#define F_TESTSOME(SUF, IS_F08)                                                                  \
    void mpi_testsome##SUF(MPI_Fint *fn, MPI_Fint *freqs, MPI_Fint *foutcount,                   \
                           MPI_Fint *findices, void *fstatuses, MPI_Fint *ierr) {                \
        F_TARGET(testsome, SUF)                                                                  \
        if (g_in_wrap > 0) {                                                                     \
            f_next(fn, freqs, foutcount, findices, fstatuses, ierr);                             \
            return;                                                                              \
        }                                                                                        \
        int n = fn ? (int)(*fn) : 0;                                                             \
        size_t stride_b = f_status_bytes(IS_F08);                                                \
        void *own = NULL;                                                                        \
        void *used_sts = fstatuses;                                                              \
        if (n > 0 && stride_b > 0 && f_statuses_is_ignored(fstatuses)) {                         \
            own = calloc((size_t)n, stride_b);                                                   \
            if (own) used_sts = own;                                                             \
        }                                                                                        \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        uint64_t *bits = f_snapshot(freqs, n);                                                   \
        g_in_wrap++;                                                                             \
        f_next(fn, freqs, foutcount, findices, used_sts, &local_ierr);                           \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        int has_st = (local_ierr == MPI_SUCCESS && !f_statuses_is_ignored(used_sts));            \
        if (bits && local_ierr == MPI_SUCCESS && foutcount && *foutcount != MPI_UNDEFINED) {     \
            for (int k = 0; k < *foutcount; k++) {                                               \
                int idx1 = (int)findices[k];                                                     \
                if (idx1 >= 1 && idx1 <= n) {                                                    \
                    MPI_Status c_st;                                                             \
                    int ok = has_st && stride_b > 0 &&                                           \
                             f_status_to_c((const char *)used_sts + (size_t)k * stride_b,        \
                                           (IS_F08), &c_st);                                     \
                    complete_bits(bits[idx1 - 1], ok ? &c_st : NULL);                            \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
        free(bits);                                                                              \
        free(own);                                                                               \
    }
F_TESTSOME(_, 0)
F_TESTSOME(_f08_, 1)

#define F_REQUEST_FREE(SUF)                                                                      \
    void mpi_request_free##SUF(MPI_Fint *freq, MPI_Fint *ierr) {                                 \
        F_TARGET(request_free, SUF)                                                              \
        if (g_in_wrap > 0) { f_next(freq, ierr); return; }                                       \
        uint64_t bits = freq ? f_req_bits(*freq) : 0;                                            \
        g_in_wrap++;                                                                             \
        f_next(freq, ierr);                                                                      \
        g_in_wrap--;                                                                             \
        persist_remove(bits);                                                                    \
        complete_bits(bits, NULL);                                                               \
    }
F_REQUEST_FREE(_)
F_REQUEST_FREE(_f08_)

#define F_COLL(BASE, CNAME, SUF, IS_TS, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)                \
    void mpi_##BASE##SUF PARAMS {                                                                \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) { f_next ARGS; return; }                                              \
        int f_is_ts = (IS_TS);                                                                   \
        (void)f_is_ts;                                                                           \
        coll_begin(CNAME, MPI_Comm_f2c(*(FCOMM)), (ROOT), (FDT), (int64_t)(CNT), (FOP),          \
                   __builtin_return_address(0));                                                 \
        g_in_wrap++;                                                                             \
        f_next ARGS;                                                                             \
        g_in_wrap--;                                                                             \
        coll_end();                                                                              \
    }
#define F_COLL_PAIR(BASE, CNAME, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)    \
    F_COLL(BASE, CNAME, _, 0, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)       \
    F_COLL(BASE, CNAME, _f08_, 0, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)
#define F_COLL_TRIPLE(BASE, CNAME, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)  \
    F_COLL(BASE, CNAME, _, 0, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)       \
    F_COLL(BASE, CNAME, _f08_, 0, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)   \
    F_COLL(BASE, CNAME, _f08ts_, 1, PARAMS, ARGS, FCOMM, ROOT, FDT, CNT, FOP)

F_COLL_PAIR(barrier, "MPI_Barrier",
            (MPI_Fint *fc, MPI_Fint *ierr), (fc, ierr),
            fc, -1, MPI_DATATYPE_NULL, -1, MPI_OP_NULL)
F_COLL_TRIPLE(bcast, "MPI_Bcast",
              (void *b, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *root, MPI_Fint *fc, MPI_Fint *ierr),
              (b, n, ft, root, fc, ierr),
              fc, (int)(*root), MPI_Type_f2c(*ft), (int)(*n), MPI_OP_NULL)
F_COLL_TRIPLE(reduce, "MPI_Reduce",
              (const void *s, void *r, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *fop, MPI_Fint *root,
               MPI_Fint *fc, MPI_Fint *ierr),
              (s, r, n, ft, fop, root, fc, ierr),
              fc, (int)(*root), MPI_Type_f2c(*ft), (int)(*n), MPI_Op_f2c(*fop))
F_COLL_TRIPLE(allreduce, "MPI_Allreduce",
              (const void *s, void *r, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *fop, MPI_Fint *fc,
               MPI_Fint *ierr),
              (s, r, n, ft, fop, fc, ierr),
              fc, -1, MPI_Type_f2c(*ft), (int)(*n), MPI_Op_f2c(*fop))
F_COLL_TRIPLE(gather, "MPI_Gather",
              (const void *s, MPI_Fint *sn, MPI_Fint *fst, void *r, MPI_Fint *rn, MPI_Fint *frt,
               MPI_Fint *root, MPI_Fint *fc, MPI_Fint *ierr),
              (s, sn, fst, r, rn, frt, root, fc, ierr),
              fc, (int)(*root),
              MPI_Type_f2c(f_is_in_place_ex(s, f_is_ts) ? *frt : *fst),
              (int)(f_is_in_place_ex(s, f_is_ts) ? *rn : *sn), MPI_OP_NULL)
F_COLL_TRIPLE(gatherv, "MPI_Gatherv",
              (const void *s, MPI_Fint *sn, MPI_Fint *fst, void *r, const MPI_Fint *rcnts,
               const MPI_Fint *displs, MPI_Fint *frt, MPI_Fint *root, MPI_Fint *fc, MPI_Fint *ierr),
              (s, sn, fst, r, rcnts, displs, frt, root, fc, ierr),
              fc, (int)(*root),
              MPI_Type_f2c(f_is_in_place_ex(s, f_is_ts) ? *frt : *fst),
              f_is_in_place_ex(s, f_is_ts) ? -1 : (int)(*sn), MPI_OP_NULL)
F_COLL_TRIPLE(scatter, "MPI_Scatter",
              (const void *s, MPI_Fint *sn, MPI_Fint *fst, void *r, MPI_Fint *rn, MPI_Fint *frt,
               MPI_Fint *root, MPI_Fint *fc, MPI_Fint *ierr),
              (s, sn, fst, r, rn, frt, root, fc, ierr),
              fc, (int)(*root),
              MPI_Type_f2c(f_is_in_place_ex(r, f_is_ts) ? *fst : *frt),
              (int)(f_is_in_place_ex(r, f_is_ts) ? *sn : *rn), MPI_OP_NULL)
F_COLL_TRIPLE(scatterv, "MPI_Scatterv",
              (const void *s, const MPI_Fint *scnts, const MPI_Fint *displs, MPI_Fint *fst,
               void *r, MPI_Fint *rn, MPI_Fint *frt, MPI_Fint *root, MPI_Fint *fc, MPI_Fint *ierr),
              (s, scnts, displs, fst, r, rn, frt, root, fc, ierr),
              fc, (int)(*root),
              MPI_Type_f2c(f_is_in_place_ex(r, f_is_ts) ? *fst : *frt),
              f_is_in_place_ex(r, f_is_ts) ? -1 : (int)(*rn), MPI_OP_NULL)
F_COLL_TRIPLE(allgather, "MPI_Allgather",
              (const void *s, MPI_Fint *sn, MPI_Fint *fst, void *r, MPI_Fint *rn, MPI_Fint *frt,
               MPI_Fint *fc, MPI_Fint *ierr),
              (s, sn, fst, r, rn, frt, fc, ierr),
              fc, -1,
              MPI_Type_f2c(f_is_in_place_ex(s, f_is_ts) ? *frt : *fst),
              (int)(f_is_in_place_ex(s, f_is_ts) ? *rn : *sn), MPI_OP_NULL)
F_COLL_TRIPLE(allgatherv, "MPI_Allgatherv",
              (const void *s, MPI_Fint *sn, MPI_Fint *fst, void *r, const MPI_Fint *rcnts,
               const MPI_Fint *displs, MPI_Fint *frt, MPI_Fint *fc, MPI_Fint *ierr),
              (s, sn, fst, r, rcnts, displs, frt, fc, ierr),
              fc, -1,
              MPI_Type_f2c(f_is_in_place_ex(s, f_is_ts) ? *frt : *fst),
              f_is_in_place_ex(s, f_is_ts) ? -1 : (int)(*sn), MPI_OP_NULL)
F_COLL_TRIPLE(alltoall, "MPI_Alltoall",
              (const void *s, MPI_Fint *sn, MPI_Fint *fst, void *r, MPI_Fint *rn, MPI_Fint *frt,
               MPI_Fint *fc, MPI_Fint *ierr),
              (s, sn, fst, r, rn, frt, fc, ierr),
              fc, -1,
              MPI_Type_f2c(f_is_in_place_ex(s, f_is_ts) ? *frt : *fst),
              (int)(f_is_in_place_ex(s, f_is_ts) ? *rn : *sn), MPI_OP_NULL)
F_COLL_TRIPLE(alltoallv, "MPI_Alltoallv",
              (const void *s, const MPI_Fint *scnts, const MPI_Fint *sdispls, MPI_Fint *fst,
               void *r, const MPI_Fint *rcnts, const MPI_Fint *rdispls, MPI_Fint *frt,
               MPI_Fint *fc, MPI_Fint *ierr),
              (s, scnts, sdispls, fst, r, rcnts, rdispls, frt, fc, ierr),
              fc, -1,
              MPI_Type_f2c(f_is_in_place_ex(s, f_is_ts) ? *frt : *fst), -1, MPI_OP_NULL)
F_COLL_TRIPLE(reduce_scatter, "MPI_Reduce_scatter",
              (const void *s, void *r, const MPI_Fint *rcnts, MPI_Fint *ft, MPI_Fint *fop,
               MPI_Fint *fc, MPI_Fint *ierr),
              (s, r, rcnts, ft, fop, fc, ierr),
              fc, -1, MPI_Type_f2c(*ft), -1, MPI_Op_f2c(*fop))
F_COLL_TRIPLE(reduce_scatter_block, "MPI_Reduce_scatter_block",
              (const void *s, void *r, MPI_Fint *rcnt, MPI_Fint *ft, MPI_Fint *fop,
               MPI_Fint *fc, MPI_Fint *ierr),
              (s, r, rcnt, ft, fop, fc, ierr),
              fc, -1, MPI_Type_f2c(*ft), (int)(*rcnt), MPI_Op_f2c(*fop))
F_COLL_TRIPLE(scan, "MPI_Scan",
              (const void *s, void *r, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *fop, MPI_Fint *fc,
               MPI_Fint *ierr),
              (s, r, n, ft, fop, fc, ierr),
              fc, -1, MPI_Type_f2c(*ft), (int)(*n), MPI_Op_f2c(*fop))
F_COLL_TRIPLE(exscan, "MPI_Exscan",
              (const void *s, void *r, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *fop, MPI_Fint *fc,
               MPI_Fint *ierr),
              (s, r, n, ft, fop, fc, ierr),
              fc, -1, MPI_Type_f2c(*ft), (int)(*n), MPI_Op_f2c(*fop))

/* Collective MPI-IO Fortran bindings (WI-099); every PARAMS list names the file handle `fh`. */
#define F_FILE_COLL(BASE, CNAME, SUF, PARAMS, ARGS, FDT, CNT)                                    \
    void mpi_##BASE##SUF PARAMS {                                                                \
        F_TARGET(BASE, SUF)                                                                      \
        if (g_in_wrap > 0) { f_next ARGS; return; }                                              \
        MPI_Comm fc = file_coll_comm(MPI_File_f2c(*(fh)));                                       \
        if (fc != MPI_COMM_NULL)                                                                 \
            coll_begin(CNAME, fc, -1, MPI_Type_f2c(*(FDT)), (int64_t)(*(CNT)), MPI_OP_NULL,      \
                       __builtin_return_address(0));                                             \
        g_in_wrap++;                                                                             \
        f_next ARGS;                                                                             \
        g_in_wrap--;                                                                             \
        if (fc != MPI_COMM_NULL) coll_end();                                                     \
    }
#define F_FILE_COLL_TRIPLE(BASE, CNAME, PARAMS, ARGS, FDT, CNT) \
    F_FILE_COLL(BASE, CNAME, _, PARAMS, ARGS, FDT, CNT)         \
    F_FILE_COLL(BASE, CNAME, _f08_, PARAMS, ARGS, FDT, CNT)     \
    F_FILE_COLL(BASE, CNAME, _f08ts_, PARAMS, ARGS, FDT, CNT)

F_FILE_COLL_TRIPLE(file_write_all, "MPI_File_write_all",
                   (MPI_Fint *fh, const void *buf, MPI_Fint *count, MPI_Fint *fdt, void *fstatus,
                    MPI_Fint *ierr),
                   (fh, buf, count, fdt, fstatus, ierr), fdt, count)
F_FILE_COLL_TRIPLE(file_read_all, "MPI_File_read_all",
                   (MPI_Fint *fh, void *buf, MPI_Fint *count, MPI_Fint *fdt, void *fstatus,
                    MPI_Fint *ierr),
                   (fh, buf, count, fdt, fstatus, ierr), fdt, count)
F_FILE_COLL_TRIPLE(file_write_at_all, "MPI_File_write_at_all",
                   (MPI_Fint *fh, MPI_Offset *off, const void *buf, MPI_Fint *count,
                    MPI_Fint *fdt, void *fstatus, MPI_Fint *ierr),
                   (fh, off, buf, count, fdt, fstatus, ierr), fdt, count)
F_FILE_COLL_TRIPLE(file_read_at_all, "MPI_File_read_at_all",
                   (MPI_Fint *fh, MPI_Offset *off, void *buf, MPI_Fint *count,
                    MPI_Fint *fdt, void *fstatus, MPI_Fint *ierr),
                   (fh, off, buf, count, fdt, fstatus, ierr), fdt, count)

#define F_NBC(BASE, SUF, PARAMS, ARGS)                                                           \
    void mpi_##BASE##SUF PARAMS {                                                                \
        F_TARGET(BASE, SUF)                                                                      \
        MPI_Fint local_ierr = MPI_SUCCESS;                                                       \
        if (g_in_wrap > 0) {                                                                     \
            f_next ARGS;                                                                         \
            if (ierr) *ierr = local_ierr;                                                        \
            return;                                                                              \
        }                                                                                        \
        jitter();                                                                                \
        g_in_wrap++;                                                                             \
        f_next ARGS;                                                                             \
        g_in_wrap--;                                                                             \
        if (ierr) *ierr = local_ierr;                                                            \
        if (local_ierr == MPI_SUCCESS && freq) {                                                 \
            MPI_Request cr = MPI_Request_f2c(*freq);                                             \
            nbc_add(&cr);                                                                        \
        }                                                                                        \
    }
#define F_NBC_PAIR(BASE, PARAMS, ARGS) \
    F_NBC(BASE, _, PARAMS, ARGS)       \
    F_NBC(BASE, _f08_, PARAMS, ARGS)
#define F_NBC_TRIPLE(BASE, PARAMS, ARGS) \
    F_NBC(BASE, _, PARAMS, ARGS)         \
    F_NBC(BASE, _f08_, PARAMS, ARGS)     \
    F_NBC(BASE, _f08ts_, PARAMS, ARGS)

F_NBC_PAIR(ibarrier, (MPI_Fint *fc, MPI_Fint *freq, MPI_Fint *ierr), (fc, freq, &local_ierr))
F_NBC_TRIPLE(ibcast,
             (void *b, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *root, MPI_Fint *fc, MPI_Fint *freq,
              MPI_Fint *ierr),
             (b, n, ft, root, fc, freq, &local_ierr))
F_NBC_TRIPLE(iallreduce,
             (const void *s, void *r, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *fop, MPI_Fint *fc,
              MPI_Fint *freq, MPI_Fint *ierr),
             (s, r, n, ft, fop, fc, freq, &local_ierr))
F_NBC_TRIPLE(ireduce,
             (const void *s, void *r, MPI_Fint *n, MPI_Fint *ft, MPI_Fint *fop, MPI_Fint *root,
              MPI_Fint *fc, MPI_Fint *freq, MPI_Fint *ierr),
             (s, r, n, ft, fop, root, fc, freq, &local_ierr))
