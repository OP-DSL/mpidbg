/*
 * Tier-B Benchmark TB-06: Boundary-Only Loss Tangent Partition Divergence Hang
 * Inspired by: awslabs/palace#981 (ranks without lossy boundary elements have has_imag == 0 and
 * enter a collective MPI_Allreduce, while the boundary-owning rank has has_imag == 1 and enters
 * a boundary damping loop first).
 */
#include <mpi.h>
#include <unistd.h>

static void compute_boundary_damping(int local_boundary_elems, double loss_tangent) {
    volatile double acc = loss_tangent * (double)local_boundary_elems;
    for (int i = 0; i < 400; i++) {
        acc += 1e-6;
        usleep(10000);
    }
}

static void assemble_curl_curl_system(MPI_Comm comm, int rank, int nprocs) {
    double freq_ghz = 5.0;
    int local_boundary_elems = (rank == nprocs - 1) ? 12 : 0;
    double port_loss_tangent = (local_boundary_elems > 0) ? 0.025 : 0.0;
    int has_imag = (port_loss_tangent > 0.0) ? 1 : 0;

    if (has_imag) {
        compute_boundary_damping(local_boundary_elems, port_loss_tangent);
    } else {
        double local_energy = freq_ghz * (double)(rank + 1);
        double total_energy = 0.0;
        MPI_Allreduce(&local_energy, &total_energy, 1, MPI_DOUBLE, MPI_SUM, comm);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    assemble_curl_curl_system(MPI_COMM_WORLD, rank, nprocs);
    MPI_Finalize();
    return 0;
}
