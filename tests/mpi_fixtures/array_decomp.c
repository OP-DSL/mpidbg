/* WI-019 fixture (C, row-major): 4x4 Cartesian decomposition ("grid"), each rank owns a 3x4 interior
 * block plus a 1-cell halo (u[5][6], halo = -1). Interior value = 1000*gi + gj; one NaN is planted at
 * global (7, 9). Ranks then park in MPI_Barrier (rank 0 sleeps first). */
#include <math.h>
#include <mpi.h>
#include <unistd.h>

#define NY 3
#define NX 4
double u[NY + 2][NX + 2];

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size, dims[2] = {4, 4}, periods[2] = {0, 0}, c[2];
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    MPI_Comm_set_name(grid, "grid");
    MPI_Comm_rank(grid, &rank);
    MPI_Cart_coords(grid, rank, 2, c);
    for (int i = 0; i < NY + 2; i++)
        for (int j = 0; j < NX + 2; j++) u[i][j] = -1.0;
    for (int i = 0; i < NY; i++)
        for (int j = 0; j < NX; j++) {
            int gi = c[0] * NY + i, gj = c[1] * NX + j;
            u[i + 1][j + 1] = 1000.0 * gi + gj;
            if (gi == 7 && gj == 9) u[i + 1][j + 1] = NAN;
        }
    if (rank == 0) sleep(60);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
