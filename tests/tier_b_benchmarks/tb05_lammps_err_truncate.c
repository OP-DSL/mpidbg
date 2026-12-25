/*
 * Tier-B Benchmark TB-05: Domain-Decomposition MPI_ERR_TRUNCATE on Rank 2
 * Inspired by: lammps/lammps#3050 (MPI_Recv: MPI_ERR_TRUNCATE on rank 2 during triclinic exchange).
 */
#include <mpi.h>

static void exchange_triclinic_borders(MPI_Comm comm, int rank, int nprocs) {
    if (nprocs < 3) return;
    int triclinic_tilt_atoms = 16;
    int max_recv_atoms = (rank == 2) ? 4 : 16;
    int buf[16] = {0};

    if (rank == 0) {
        for (int i = 0; i < triclinic_tilt_atoms; i++) buf[i] = i + 1;
        MPI_Send(buf, triclinic_tilt_atoms, MPI_INT, 2, 3050, comm);
    } else if (rank == 2) {
        /* BUG: rank 2's triclinic subbox underestimated max_recv_atoms = 4 < 16! */
        MPI_Recv(buf, max_recv_atoms, MPI_INT, 0, 3050, comm, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(comm);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    exchange_triclinic_borders(MPI_COMM_WORLD, rank, nprocs);
    MPI_Finalize();
    return 0;
}
