/* Rank 1's kernel stores through a NULL device pointer; the others finish their kernel and wait in a barrier. */
#include "gpu_compat.h"
#include <mpi.h>
#include <stdio.h>
__global__ void scale_kernel(double *x, int n, int broken) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.0;
    if (broken && i == 3) {
        volatile double *p = (volatile double *)0;
        *p = 1.0;
    }
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int ndev = 0; cudaGetDeviceCount(&ndev); cudaSetDevice(rank % (ndev ? ndev : 1));
    double *d; cudaMalloc((void **)&d, 128 * sizeof(double)); cudaMemset(d, 0, 128 * sizeof(double));
    scale_kernel<<<2, 64>>>(d, 128, rank == 1);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "rank %d: %s\n", rank, cudaGetErrorString(e)); }
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
