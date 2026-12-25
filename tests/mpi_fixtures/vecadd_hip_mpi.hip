#include <hip/hip_runtime.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__global__ void saxpy_mpi_kernel(int n, double a, const double *x, double *y, int trigger_oob) {
    __shared__ double tile[64];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x] = (idx < n) ? x[idx] : 0.0;
    __syncthreads();
    if (idx < n) { /* KERNEL_LINE */
        y[idx] = a * tile[threadIdx.x] + y[idx];
    }
    if (trigger_oob && idx == 0) {
        /* Intentional illegal device address write when --gpu-fault is requested */
        volatile double *bad = (volatile double *)0xdeadbeef0000ULL;
        *bad = 1.0; /* FAULT_LINE */
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int gpu_fault = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gpu-fault") == 0) {
            gpu_fault = 1;
        }
    }

    int dev_count = 0;
    hipError_t cerr = hipGetDeviceCount(&dev_count);
    if (cerr != hipSuccess || dev_count == 0) {
        if (rank == 0) {
            fprintf(stderr, "No HIP devices visible (%s)\n", hipGetErrorString(cerr));
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    hipSetDevice(rank % dev_count);

    const int n = 256;
    double *h_x = (double *)malloc(n * sizeof(double));
    double *h_y = (double *)malloc(n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        h_x[i] = 1.0 + (double)rank;
        h_y[i] = 0.5 * (double)i;
    }

    double *d_x = NULL, *d_y = NULL;
    hipMalloc((void **)&d_x, n * sizeof(double));
    hipMalloc((void **)&d_y, n * sizeof(double));
    hipMemcpy(d_x, h_x, n * sizeof(double), hipMemcpyHostToDevice);
    hipMemcpy(d_y, h_y, n * sizeof(double), hipMemcpyHostToDevice);

    int fault_here = (gpu_fault && rank == (size - 1)) ? 1 : 0;
    hipLaunchKernelGGL(saxpy_mpi_kernel, dim3(4), dim3(64), 0, 0, n, 2.0, d_x, d_y, fault_here);
    cerr = hipDeviceSynchronize();
    if (cerr != hipSuccess) {
        fprintf(stderr, "Rank %d HIP error: %s\n", rank, hipGetErrorString(cerr));
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    hipMemcpy(h_y, d_y, n * sizeof(double), hipMemcpyDeviceToHost);
    double local_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        local_sum += h_y[i];
    }
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("vecadd_hip_mpi OK: size=%d devices=%d global_sum=%.2f\n",
               size, dev_count, global_sum);
        fflush(stdout);
    }

    hipFree(d_x);
    hipFree(d_y);
    free(h_x);
    free(h_y);
    MPI_Finalize();
    return 0;
}
