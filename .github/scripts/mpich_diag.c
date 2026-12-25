/* Prints how each rank sees its MPI/PMI environment: used to diagnose launches under the debugger. */
#include <dirent.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(int argc, char **argv) {
    const char *fd = getenv("PMI_FD"), *pr = getenv("PMI_RANK"), *ps = getenv("PMI_SIZE");
    char fds[256] = "";
    DIR *d = opendir("/proc/self/fd");
    for (struct dirent *e; d && (e = readdir(d));)
        if (e->d_name[0] != '.' && strlen(fds) < 200) { strcat(fds, e->d_name); strcat(fds, " "); }
    if (d) closedir(d);
    fprintf(stderr, "[diag pid %d] PMI_FD=%s PMI_RANK=%s PMI_SIZE=%s open fds: %s\n", getpid(),
            fd ? fd : "-", pr ? pr : "-", ps ? ps : "-", fds);
    int rank = -1, size = -1;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    fprintf(stderr, "[diag pid %d] after MPI_Init: rank %d of %d\n", getpid(), rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
