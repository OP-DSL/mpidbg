! WI-083 fixture: Fortran ALLOCATE / DEALLOCATE tracking on gfortran/CCE/flang.
module f_leak_mod
  implicit none
  real(8), pointer :: g_leaked(:) => null()
contains
  subroutine fortran_alloc_grid(rank)
    integer, intent(in) :: rank
    real(8), allocatable :: tmp(:)
    integer :: n_tmp, n_leak

    n_tmp = 262144 ! 2 MiB, cleanly deallocated
    allocate(tmp(n_tmp))
    tmp(1) = dble(rank + 1)
    deallocate(tmp)

    if (rank == 2) then
      n_leak = 1048576 ! 8 MiB leaked on rank 2
      allocate(g_leaked(n_leak))
      g_leaked(1) = 7.0d0
    end if
  end subroutine fortran_alloc_grid
end module f_leak_mod

program heap_fortran_alloc
  use mpi
  use f_leak_mod
  implicit none
  integer :: ierr, rank

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call fortran_alloc_grid(rank)
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  call MPI_Finalize(ierr)
end program heap_fortran_alloc
