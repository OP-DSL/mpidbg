/* WI-020 fixture: a 16x16 global field u(i,j) decomposed over a 2-D Cartesian grid ("grid") whose
 * shape depends on the rank count (4 ranks -> 2x2 blocks of 8x8, 8 ranks -> 4x2 blocks of 4x8), each
 * block with a 1-cell halo, so a 4-rank and an 8-rank run hold the same global array differently.
 * Each timestep fills u, then every rank meets in sync_point() (the synchronised barrierpoint).
 * Planted bug: the 8-rank run perturbs global cell (5, 9) by 1e-3 from step 3 on. */
#include <mpi.h>
#include <stdlib.h>

#define NG 16
double *u;
int g_step;
int g_ly, g_lx;

__attribute__((noinline)) void sync_point(int step) {
    (void)step;
    MPI_Barrier(MPI_COMM_WORLD);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int size, rank, dims[2] = {0, 0}, periods[2] = {0, 0}, c[2];
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Dims_create(size, 2, dims);
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    MPI_Comm_set_name(grid, "grid");
    MPI_Comm_rank(grid, &rank);
    MPI_Cart_coords(grid, rank, 2, c);
    g_ly = NG / dims[0];
    g_lx = NG / dims[1];
    int sy = g_ly + 2, sx = g_lx + 2;
    u = malloc(sizeof(double) * sy * sx);
    for (int s = 0; s < 6; s++) {
        for (int k = 0; k < sy * sx; k++) u[k] = -1.0;
        for (int i = 0; i < g_ly; i++)
            for (int j = 0; j < g_lx; j++) {
                int gi = c[0] * g_ly + i, gj = c[1] * g_lx + j;
                double v = 0.5 * s + 0.01 * gi + 0.001 * gj;
                if (size == 8 && s >= 3 && gi == 5 && gj == 9) v += 1e-3;
                u[(i + 1) * sx + (j + 1)] = v;
            }
        g_step = s;
        sync_point(s);
    }
    MPI_Finalize();
    return 0;
}
