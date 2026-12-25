/* After GPU work, rank 3 skips MPI_Allreduce and waits in MPI_Barrier (CUDA-linked ranks under cuda-gdb). */
#include "gpu_compat.h"
#include <mpi.h>
__global__ void work_kernel(double *x) { x[threadIdx.x] = threadIdx.x; }
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int ndev = 0; cudaGetDeviceCount(&ndev); cudaSetDevice(rank % (ndev ? ndev : 1));
    double *d; cudaMalloc((void **)&d, 32 * sizeof(double));
    work_kernel<<<1, 32>>>(d); cudaDeviceSynchronize();
    double in = rank, out = 0;
    if (rank != 3) MPI_Allreduce(&in, &out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
