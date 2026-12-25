/* Stepping-latency workload: a loop of cheap compute lines and a collective per iteration. */
#include <mpi.h>

static double kernel(double x, int it) {
    double y = x * 1.0001;
    y += it;
    return y;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double acc = rank, tot = 0;
    for (int it = 0; it < 100000; ++it) {
        acc = kernel(acc, it);           /* L15: step into */
        double local = acc * 0.5;
        local += 1.0;
        MPI_Allreduce(&local, &tot, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        acc = tot / (it + 2);
    }
    MPI_Finalize();
    return 0;
}
