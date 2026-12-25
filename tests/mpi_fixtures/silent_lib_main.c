/* WI-076: the thin executable over libsilentcore.so (silent_lib_core.c): partitions the chain, asks the library for
 * the halo and the cell averages, and checks the checksum against a serial computation.
 *
 *   mpirun -np 1 ./silent_lib        -> OK
 *   mpirun -np 4 ./silent_lib        -> MISMATCH, exit status 1
 */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#include "silent_lib.h"

#define N 240

static double reference_checksum(void) {
    double s = 0.0;
    for (long g = 0; g < N; g++) s += (cell_value(g - 1) + cell_value(g) + cell_value(g + 1)) / 3.0;
    return s;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Part part = partition(rank, size);
    double *a = malloc((size_t)part.count * sizeof *a);
    for (long i = 0; i < part.count; i++) a[i] = cell_value(part.first + i);

    double left = 0.0, right = 0.0;
    fill_halo(a, &part, rank, size, &left, &right);
    double local = 0.0;
    for (long i = 0; i < part.count; i++) local += neighbor_avg(a, &part, i, left, right);
    double checksum = global_sum(local);

    int status = 0;
    if (rank == 0) {
        double expected = reference_checksum();
        printf("np=%d checksum=%.6f\n", size, checksum);
        if (fabs(checksum - expected) > 1e-9 * fabs(expected)) {
            printf("MISMATCH expected %.6f\n", expected);
            status = 1;
        } else {
            printf("OK\n");
        }
    }
    free(a);
    MPI_Finalize();
    return status;
}
