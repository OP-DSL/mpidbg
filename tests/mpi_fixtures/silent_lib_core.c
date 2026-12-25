/* WI-076: the application's code in a shared library (libsilentcore.so), as in a thin `lmp_mpi` over liblammps.so.
 *
 * The same silent decomposition bug as silent_decomp.c: fill_halo() sends the second cell of the block as the
 * neighbour's left ghost instead of the first, so the checksum is right on one rank and wrong on more. All of the
 * computation is in this library; the executable (silent_lib_main.c) only drives it. `mpidbg diff-run` has to trace
 * the library's functions to name neighbor_avg.
 */
#include <mpi.h>

#include "silent_lib.h"

#define N 240

double cell_value(long g) { return (double)(((g % N) + N) % N % 7) + 1.0; }

Part partition(int rank, int size) {
    Part p;
    long base = N / size, extra = N % size;
    p.count = base + (rank < extra ? 1 : 0);
    p.first = rank * base + (rank < extra ? rank : extra);
    return p;
}

void fill_halo(const double *a, const Part *p, int rank, int size, double *left, double *right) {
    if (size == 1) {
        *left = a[p->count - 1];
        *right = a[0];
        return;
    }
    int lnb = (rank + size - 1) % size, rnb = (rank + 1) % size;
    double to_left = a[1]; /* the defect: the first cell is what the neighbour needs */
    double to_right = a[p->count - 1];
    MPI_Sendrecv(&to_left, 1, MPI_DOUBLE, lnb, 0, right, 1, MPI_DOUBLE, rnb, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&to_right, 1, MPI_DOUBLE, rnb, 1, left, 1, MPI_DOUBLE, lnb, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

double neighbor_avg(const double *a, const Part *p, long i, double left, double right) {
    double l = i > 0 ? a[i - 1] : left;
    double r = i < p->count - 1 ? a[i + 1] : right;
    return (l + a[i] + r) / 3.0;
}

double global_sum(double local) {
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return total;
}
