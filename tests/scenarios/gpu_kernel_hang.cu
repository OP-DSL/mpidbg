/* Rank 2's kernel spins forever on a device flag nobody sets; the other ranks wait in MPI_Barrier. */
#include "gpu_compat.h"
#include <mpi.h>
__global__ void spin_kernel(volatile int *flag) {
    while (*flag == 0) { }
}
__global__ void ok_kernel(volatile int *flag) {
    if (threadIdx.x == 0) *flag = 1;
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int ndev = 0; cudaGetDeviceCount(&ndev); cudaSetDevice(rank % (ndev ? ndev : 1));
    int *flag; cudaMalloc((void **)&flag, sizeof(int)); cudaMemset(flag, 0, sizeof(int));
    if (rank == 2) spin_kernel<<<1, 32>>>(flag); else ok_kernel<<<1, 32>>>(flag);
    cudaDeviceSynchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
