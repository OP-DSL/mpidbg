/* Rank 1's kernel launches one block too few, leaving the tail of its array untouched; its checksum differs. */
#include "gpu_compat.h"
#include <mpi.h>
#include <stdlib.h>
__global__ void fill_kernel(double *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.0;
}
double g_checksum;
void verify(const double *h, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += h[i];
    g_checksum = s;
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int ndev = 0; cudaGetDeviceCount(&ndev); cudaSetDevice(rank % (ndev ? ndev : 1));
    const int n = 256;
    double *d, *h = (double *)calloc(n, sizeof(double));
    cudaMalloc((void **)&d, n * sizeof(double)); cudaMemset(d, 0, n * sizeof(double));
    int blocks = (n + 63) / 64 - (rank == 1 ? 1 : 0);
    fill_kernel<<<blocks, 64>>>(d, n);
    cudaDeviceSynchronize();
    cudaMemcpy(h, d, n * sizeof(double), cudaMemcpyDeviceToHost);
    verify(h, n);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
