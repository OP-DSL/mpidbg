! Same as ip_null_deref_f.f90 with `use mpi_f08`, which initialises through mpi_init_f08_ (BUG-021)
! BEGIN_MBB_HEADER
!  $ mpirun -np 2 ${EXE}
!  | ERROR: InvalidParam
! END_MBB_HEADER
program p
  use mpi_f08
  integer :: rank, ierr
  integer, pointer :: q(:)
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  nullify(q)
  if (rank == 1) q(3) = 7 ! ERROR
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  call MPI_Finalize(ierr)
end program p
