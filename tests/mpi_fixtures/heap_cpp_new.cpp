// WI-083 fixture: C++ operator new[] / delete[] and std::vector heap tracking.
#include <mpi.h>
#include <vector>

static volatile double *g_leaked_arr = nullptr;
static std::vector<double> *g_leaked_vec = nullptr;

__attribute__((noinline)) static void cpp_alloc_step(int rank) {
    double *tmp = new double[262144]; // 2 MiB, properly deleted
    tmp[0] = rank + 1.0;
    delete[] tmp;

    if (rank == 1) {
        double *leak = new double[1048576]; // 8 MiB leaked on rank 1
        leak[0] = 42.0;
        g_leaked_arr = leak;
    }
    if (rank == 2) {
        g_leaked_vec = new std::vector<double>(524288, 3.14); // 4 MiB vector leaked on rank 2
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    cpp_alloc_step(rank);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
