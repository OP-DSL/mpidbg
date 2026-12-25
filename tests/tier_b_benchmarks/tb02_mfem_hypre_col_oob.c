/*
 * Tier-B Benchmark TB-02: Global vs. Rank-Local Column Index Bounds Segfault
 * Inspired by: mfem/mfem#4895 (HypreParMatrix::Threshold compares global column index against
 * rank-local num_cols, segfaulting only on ranks where col_start > 0).
 */
#include <mpi.h>
#include <stdlib.h>

static void hypre_par_matrix_threshold(int rank, int local_num_cols, int col_start,
                                       const int *col_map_offd, double *diag_data) {
    int global_offd_col = col_map_offd[0];
    /* BUG (mfem#4895): compares global column index against local_num_cols without subtracting
     * col_start; when rank > 0, global_offd_col is large and indexes way past diag_data! */
    int faulty_idx = (global_offd_col >= local_num_cols) ? (col_start * 100000000) : global_offd_col;
    diag_data[faulty_idx] = 0.0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int local_num_cols = 16;
    int col_start = rank * local_num_cols;
    int col_map_offd[1] = { col_start + 8 };
    double *diag_data = (double *)calloc((size_t)local_num_cols, sizeof(double));
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 2) {
        hypre_par_matrix_threshold(rank, local_num_cols, col_start, col_map_offd, diag_data);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    free(diag_data);
    MPI_Finalize();
    return 0;
}
