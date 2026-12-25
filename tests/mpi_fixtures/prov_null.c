/*
 * WI-061: a NULL pointer that comes from a lookup whose ownership test is wrong.
 *
 * Every rank owns five consecutive columns of a global row, keeps pointers to them, and looks neighbours up by their
 * global column index (own columns, then two halo columns, else NULL). column_is_owned() compares the global index
 * with the local count instead of with [first, first + count): rank 0 is right by accident, every other rank
 * misclassifies its columns, and assemble() dereferences a NULL on rank 1. The fault is in assemble(); the defect is
 * in column_is_owned(), two calls away, which is what `provenance` has to name.
 *
 *   prov_null            the bug
 *   prov_null --fixed    the correct ownership test: completes
 *   prov_null --plain    faults on a plain NULL local, no call feeds the statement
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COLS 5

typedef struct {
    long first, count, total;
    double *rows[COLS];
    long ghost_col[2];
    double ghost[2];
} ColumnMap;

static int fixed;

static int column_is_owned(const ColumnMap *m, long col) {
    if (fixed) return col >= m->first && col < m->first + m->count;
    return col >= 0 && col < m->count; /* SITE:defect: a global index against the local count */
}

const double *column_value(const ColumnMap *m, long global_col) {
    static const double zero = 0.0;
    if (global_col < 0 || global_col >= m->total) return &zero;
    if (column_is_owned(m, global_col)) return m->rows[global_col - m->first];
    for (int k = 0; k < 2; k++)
        if (m->ghost_col[k] == global_col) return &m->ghost[k];
    return NULL;
}

static void assemble(const ColumnMap *m, double *field) {
    for (long i = 0; i < m->count; i++) {
        long g = m->first + i;
        field[i] = *column_value(m, g) + 0.5 * (*column_value(m, g - 1) + *column_value(m, g + 1)); /* SITE:fault */
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size, plain = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--fixed")) fixed = 1;
        if (!strcmp(argv[i], "--plain")) plain = 1;
    }
    double *owned = malloc(COLS * sizeof *owned);
    for (int i = 0; i < COLS; i++) owned[i] = rank * COLS + i + 1.0;
    ColumnMap *m = calloc(1, sizeof *m);
    m->first = (long)rank * COLS;
    m->count = COLS;
    m->total = (long)size * COLS;
    for (int i = 0; i < COLS; i++) m->rows[i] = &owned[i];
    m->ghost_col[0] = m->first - 1;
    m->ghost_col[1] = m->first + COLS;
    m->ghost[0] = m->ghost[1] = 1.0;
    double field[COLS];
    if (plain && rank == 1) {
        double *p = NULL;
        field[0] = *p; /* SITE:plain */
    }
    assemble(m, field);
    double sum = 0.0;
    for (int i = 0; i < COLS; i++) sum += field[i];
    double total = 0.0;
    MPI_Allreduce(&sum, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) printf("prov_null: total %.1f\n", total);
    free(m);
    free(owned);
    MPI_Finalize();
    return 0;
}
