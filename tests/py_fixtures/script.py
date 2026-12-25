"""WI-021 fixture: mpi4py + C extension. Rank 1 dawdles, so the others wait in MPI_Allreduce."""
import sys, time
from mpi4py import MPI
import cext

comm = MPI.COMM_WORLD


class Solver:
    def step(self, n):
        return cext.c_kernel() + n


def run(n):
    if comm.Get_rank() == 1:
        time.sleep(5)
    return Solver().step(n)


if __name__ == "__main__":
    print("rank", comm.Get_rank(), run(1), flush=True)
