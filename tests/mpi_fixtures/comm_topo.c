/* WI-017 fixture: named sub-communicators, a Cartesian grid and an RMA window, then park.
 * 8 ranks: "grid" = 2x4 Cartesian (reorder=0, periodic in dim 1), "row" = Cart_sub rows (one per
 * grid row, same name on both), "half" = split by rank/4 whose key reverses the order, and a window
 * "halo_win" on grid. All ranks then wait in MPI_Barrier (rank 0 sleeps first). */
#include <mpi.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int dims[2] = {0, 0}, periods[2] = {0, 1};
    MPI_Dims_create(size, 2, dims);
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    MPI_Comm_set_name(grid, "grid");

    int keep_cols[2] = {0, 1};
    MPI_Comm row;
    MPI_Cart_sub(grid, keep_cols, &row);
    MPI_Comm_set_name(row, "row");

    MPI_Comm half;
    MPI_Comm_split(MPI_COMM_WORLD, rank / 4, -rank, &half); /* reversed order inside each half */
    MPI_Comm_set_name(half, "half");

    double *buf;
    MPI_Win win;
    MPI_Win_allocate(1024 * sizeof(double), sizeof(double), MPI_INFO_NULL, grid, &buf, &win);
    MPI_Win_set_name(win, "halo_win");

    if (rank == 0) sleep(60);
    MPI_Barrier(MPI_COMM_WORLD); /* ranks 1-7 park here */

    MPI_Win_free(&win);
    MPI_Finalize();
    return 0;
}
