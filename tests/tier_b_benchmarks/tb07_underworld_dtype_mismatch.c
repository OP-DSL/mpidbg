/*
 * Tier-B Benchmark TB-07: Empty-Subdomain Collective Datatype & Root Mismatch
 * Inspired by: underworldcode/underworld3#679 (empty particle rank passes default int32 array
 * instead of float64 to a collective operation).
 */
#include <mpi.h>
#include <unistd.h>

static void save_swarm_checkpoint(MPI_Comm comm, int rank, int nprocs) {
    int local_swarm_particles = (rank == nprocs - 1) ? 0 : 64;
    /* Rank N-1 has 0 particles after advection and falls back to an uninitialized int32 (4B)
     * descriptor, count=0, and root=0 while ranks 0..N-2 use double (8B), count=64, and
     * root=N-1 (so every rank thinks another rank is the broadcast root and all 4 block
     * inside MPI_Bcast with mismatched root, datatype size, and count!). */
    MPI_Datatype dtype = (local_swarm_particles > 0) ? MPI_DOUBLE : MPI_INT;
    int root = (local_swarm_particles > 0) ? (nprocs - 1) : 0;
    int count = (local_swarm_particles > 0) ? 64 : 1;
    double d_buf[64] = {0};
    int i_buf[4] = {0};
    void *ptr = (local_swarm_particles > 0) ? (void *)d_buf : (void *)i_buf;

    MPI_Bcast(ptr, count, dtype, root, comm);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    save_swarm_checkpoint(MPI_COMM_WORLD, rank, nprocs);
    MPI_Finalize();
    return 0;
}
