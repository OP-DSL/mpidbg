/* BUG-015 regression: one rank is slow to reach MPI_Init (SLOW_INIT_RANK, default 3, sleeps
 * SLOW_INIT_SECONDS, default 6), then everyone completes normally. A hang timer shorter than the
 * start-up must not call this a deadlock. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(int argc, char **argv) {
    const char *r = getenv("SLOW_INIT_RANK"), *s = getenv("SLOW_INIT_SECONDS");
    int slow = r ? atoi(r) : 3, secs = s ? atoi(s) : 6;
    const char *pr = getenv("PMI_RANK"); if (!pr) pr = getenv("OMPI_COMM_WORLD_RANK"); if (!pr) pr = getenv("SLURM_PROCID");
    if (pr && atoi(pr) == slow) sleep(secs);
    MPI_Init(&argc, &argv);
    int sum = 0, one = 1;
    MPI_Allreduce(&one, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
