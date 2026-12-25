/* WI-075: the same silent decomposition bug as silent_decomp.c, but the function where the wrong value first shows
 * is a `void` routine that writes its result through a pointer, so there is no return value for diff-run to sum.
 *
 * smooth_cell() computes the average of a cell and its two neighbours into *out. fill_halo() has the defect (it sends
 * the second cell of the block instead of the first as the left ghost of the neighbour), so smooth_cell() is the first
 * function whose results differ between np=1 and np=4: 240 calls in both runs, and the values written through `out`
 * add up differently.
 *
 *   mpirun -np 1 ./silent_outparam        -> OK
 *   mpirun -np 4 ./silent_outparam        -> MISMATCH, exit status 1
 */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N 240 /* divisible by 1, 2, 3, 4, 5, 6 */

typedef struct {
    long first, count;
} Part;

static double cell_value(long g) { return (double)(((g % N) + N) % N % 7) + 1.0; }

static Part partition(int rank, int size) {
    Part p;
    long base = N / size, extra = N % size;
    p.count = base + (rank < extra ? 1 : 0);
    p.first = rank * base + (rank < extra ? rank : extra);
    return p;
}

static void fill_halo(const double *a, const Part *p, int rank, int size, double *left, double *right) {
    if (size == 1) {
        *left = a[p->count - 1];
        *right = a[0];
        return;
    }
    int lnb = (rank + size - 1) % size, rnb = (rank + 1) % size;
    double to_left = a[1];
    double to_right = a[p->count - 1];
    MPI_Sendrecv(&to_left, 1, MPI_DOUBLE, lnb, 0, right, 1, MPI_DOUBLE, rnb, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&to_right, 1, MPI_DOUBLE, rnb, 1, left, 1, MPI_DOUBLE, lnb, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

static void smooth_cell(const double *a, const Part *p, long i, double left, double right, double *out) {
    double l = i > 0 ? a[i - 1] : left;
    double r = i < p->count - 1 ? a[i + 1] : right;
    *out = (l + a[i] + r) / 3.0;
}

static double global_sum(double local) {
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return total;
}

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
    for (long i = 0; i < part.count; i++) {
        double v = 0.0;
        smooth_cell(a, &part, i, left, right, &v);
        local += v;
    }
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
