/* WI-076: the interface of libsilentcore.so, used by silent_lib_main.c. */
#ifndef SILENT_LIB_H
#define SILENT_LIB_H

typedef struct {
    long first, count;
} Part;

double cell_value(long g);
Part partition(int rank, int size);
void fill_halo(const double *a, const Part *p, int rank, int size, double *left, double *right);
double neighbor_avg(const double *a, const Part *p, long i, double left, double right);
double global_sum(double local);

#endif
