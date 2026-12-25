/*
 * WI-070: ranks reach the same collective sequence number from different call sites.
 *
 * Every rank reduces through the same helper, so the MPI_Allreduce is issued from one line whichever caller got
 * there. The last rank "has a port" and skips the reduction in finish(); its next reduction, in main(), is matched
 * with the others' call from finish(). The data is combined in the wrong places and the job hangs one reduction
 * later. Only the call chain above the helper tells the two calls apart.
 *
 *   collective_site            the bug: the last rank skips the reduction in finish()
 *   collective_site --fixed    everybody reduces in finish(): correct
 *   collective_site --branch   rank 0 broadcasts from one line, the others from another: legal, same count
 */
#include <mpi.h>
#include <stdio.h>
#include <string.h>

static double global_sum(double local, MPI_Comm comm) {
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm); /* SITE:helper */
    return total;
}

static double finish(int has_port, double local, MPI_Comm comm) {
    double energy = 0.0;
    if (!has_port) energy = global_sum(local, comm); /* SITE:finish */
    return energy;
}

int main(int argc, char **argv) {
    int fixed = 0, branch = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fixed") == 0) fixed = 1;
        if (strcmp(argv[i], "--branch") == 0) branch = 1;
    }
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (branch) {
        double v = rank == 0 ? 42.0 : 0.0;
        if (rank == 0)
            MPI_Bcast(&v, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD); /* SITE:root */
        else
            MPI_Bcast(&v, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD); /* SITE:others */
        double sum = global_sum(v, MPI_COMM_WORLD);
        if (rank == 0) printf("branch sum=%.1f\n", sum);
        MPI_Finalize();
        return 0;
    }

    int has_port = !fixed && rank == size - 1;
    double energy = finish(has_port, rank + 1.0, MPI_COMM_WORLD); /* SITE:call_finish */
    double checksum = global_sum(2.0 * rank, MPI_COMM_WORLD);     /* SITE:call_main */
    if (rank == 0) printf("energy=%.1f checksum=%.1f\n", energy, checksum);
    MPI_Finalize();
    return 0;
}
