// WI-082 fixture: CUDA + MPI GPU memory tracking (`cudaMalloc`/`cudaMallocManaged`/`cudaFree`),
// `ptrinfo` GPU device pointer classification, and `compute-sanitizer` OOB kernel detection.
#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>
#include <string.h>

static void *volatile g_gpu_leak = nullptr;
static void *volatile g_gpu_managed = nullptr;

__global__ void oob_write_kernel(float *buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // intentional off-by-one OOB write when i == n!
        buf[i] = (float)i;
    }
}

__attribute__((noinline)) static void *alloc_gpu_field(int rank) {
    void *tmp = nullptr;
    if (cudaMalloc(&tmp, 2u << 20) == cudaSuccess) {
        cudaFree(tmp);
    }
    void *managed = nullptr;
    if (cudaMallocManaged(&managed, 512u << 10) == cudaSuccess) {
        g_gpu_managed = managed;
    }
    size_t sz = (rank == 1) ? (8u << 20) : (256u << 10);
    void *dev = nullptr;
    if (cudaMalloc(&dev, sz) == cudaSuccess) {
        g_gpu_leak = dev;
    }
    return dev;
}

__attribute__((noinline)) static void inspect_gpu_ptr(void *d_buf) {
    if (d_buf == (void *)0x1) printf("%p\n", d_buf);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int do_oob = (argc > 1 && strcmp(argv[1], "--oob") == 0);
    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "rank %d: no CUDA device available (%s)\n", rank, cudaGetErrorString(ce));
        MPI_Finalize();
        return 2;
    }
    cudaSetDevice(rank % dev_count);

    if (do_oob) {
        float *d_arr = nullptr;
        int n = 16;
        cudaMalloc(&d_arr, (size_t)n * sizeof(float));
        oob_write_kernel<<<1, 32>>>(d_arr, n);
        cudaDeviceSynchronize();
        cudaFree(d_arr);
    } else {
        void *d_buf = alloc_gpu_field(rank);
        MPI_Barrier(MPI_COMM_WORLD);
        inspect_gpu_ptr(d_buf);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
