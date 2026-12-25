/*
 * Tier-B Benchmark TB-01: Collective Barrier Inside Scope Cleanup After Rank-Local Failure
 * Inspired by: geodynamics/aspect#4984 (deal.II TableHandler::write_text collective destructor
 * during rank-local Newton failure cleanup).
 */
#include <mpi.h>
#include <unistd.h>

static void table_handler_write_gnuplot(MPI_Comm comm, int step) {
    double global_norm = 0.0;
    double local_contrib = (double)step;
    /* Destructor/cleanup path calls a collective barrier across MPI_COMM_WORLD! */
    MPI_Allreduce(&local_contrib, &global_norm, 1, MPI_DOUBLE, MPI_SUM, comm);
}

static void assemble_stokes_system(MPI_Comm comm, int rank, int nprocs) {
    int local_qpoints = 64;
    double min_viscosity = (rank == nprocs - 1) ? -1.25 : 100.0;
    int jacobian_singular = (min_viscosity <= 0.0) ? 1 : 0;

    if (jacobian_singular) {
        /* Rank N-1 aborts Newton assembly early and cleans up its scope, which calls
         * table_handler_write_gnuplot(MPI_COMM_WORLD) while ranks 0..N-2 enter a point-to-point
         * ghost exchange loop first! */
        table_handler_write_gnuplot(comm, local_qpoints);
        return;
    }

    /* Ranks 0..N-2 attempt to exchange ghost pressures with their right neighbor (including N-1) */
    int right = (rank + 1) % nprocs;
    int left = (rank + nprocs - 1) % nprocs;
    double send_val = min_viscosity;
    double recv_val = 0.0;
    MPI_Sendrecv(&send_val, 1, MPI_DOUBLE, right, 101,
                 &recv_val, 1, MPI_DOUBLE, left, 101, comm, MPI_STATUS_IGNORE);
    table_handler_write_gnuplot(comm, local_qpoints);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    assemble_stokes_system(MPI_COMM_WORLD, rank, nprocs);
    MPI_Finalize();
    return 0;
}
