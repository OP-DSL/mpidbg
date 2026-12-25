// C++ MPI fixture for WI-063: exception thrown on one rank unwinds through an RAII destructor
// whose body invokes a blocking collective (MPI_Barrier) while peer ranks enter MPI_Allreduce.
#include <mpi.h>
#include <cstdio>
#include <stdexcept>

struct ScopedCollectiveGuard {
    MPI_Comm comm;
    explicit ScopedCollectiveGuard(MPI_Comm c) : comm(c) {}
    __attribute__((noinline)) ~ScopedCollectiveGuard() {
        // Blocking collective executed during stack unwinding on the throwing rank.
        MPI_Barrier(comm);
    }
};

__attribute__((noinline)) static double validate_local_cell(int rank, int step) {
    if (rank == 2 && step == 1) {
        throw std::runtime_error("cell jacobian out of range");
    }
    return static_cast<double>(rank + 1) * 0.5;
}

__attribute__((noinline)) static double run_step(MPI_Comm comm, int rank, int step) {
    ScopedCollectiveGuard guard(comm);
    double local_val = validate_local_cell(rank, step);
    double global_sum = 0.0;
    // Peers enter MPI_Allreduce while rank 2 unwinds into ~ScopedCollectiveGuard -> MPI_Barrier.
    MPI_Allreduce(&local_val, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    return global_sum;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double total = 0.0;
    try {
        total += run_step(MPI_COMM_WORLD, rank, 0);
        total += run_step(MPI_COMM_WORLD, rank, 1);
    } catch (const std::exception &e) {
        if (rank == 0) {
            std::fprintf(stderr, "caught: %s\n", e.what());
        }
    }
    if (rank == 0) {
        std::printf("total=%.3f\n", total);
    }
    MPI_Finalize();
    return 0;
}
