// WI-082 / WI-106 fixture: HIP + MPI GPU memory tracking (`hipMalloc`, `hipHostMalloc`,
// `hipFree`, `hipHostFree`, `hipFreeHost`) and `ptrinfo` GPU device pointer classification.
#include <hip/hip_runtime.h>
#include <mpi.h>
#include <stdio.h>
#include <string.h>

static void *volatile g_gpu_leak = nullptr;
static void *volatile g_gpu_pinned = nullptr;

__attribute__((noinline)) static void *alloc_hip_field(int rank) {
    void *tmp = nullptr;
    if (hipMalloc(&tmp, 2u << 20) == hipSuccess) {
        (void)hipFree(tmp);
    }
    void *h1 = nullptr;
    if (hipHostMalloc(&h1, 256u << 10, hipHostMallocDefault) == hipSuccess) {
        (void)hipHostFree(h1);
    }
    void *h2 = nullptr;
    if (hipHostMalloc(&h2, 128u << 10, hipHostMallocDefault) == hipSuccess) {
        (void)hipFreeHost(h2);
    }
    void *pinned = nullptr;
    if (hipHostMalloc(&pinned, 512u << 10, hipHostMallocDefault) == hipSuccess) {
        g_gpu_pinned = pinned;
    }
    size_t sz = (rank == 1) ? (8u << 20) : (256u << 10);
    void *dev = nullptr;
    if (hipMalloc(&dev, sz) == hipSuccess) {
        g_gpu_leak = dev;
    }
    return dev;
}

__attribute__((noinline)) static void inspect_hip_ptr(void *d_buf) {
    if (d_buf == (void *)0x1) printf("%p\n", d_buf);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int dev_count = 0;
    hipError_t he = hipGetDeviceCount(&dev_count);
    if (he != hipSuccess || dev_count <= 0) {
        fprintf(stderr, "rank %d: no HIP device available (%s)\n", rank, hipGetErrorString(he));
        MPI_Finalize();
        return 2;
    }
    (void)hipSetDevice(rank % dev_count);

    void *d_buf = alloc_hip_field(rank);
    MPI_Barrier(MPI_COMM_WORLD);
    inspect_hip_ptr(d_buf);

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
