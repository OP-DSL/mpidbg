! BEGIN_MBB_HEADER
!  $ mpirun -np 3 ${EXE}
!  | OK
! END_MBB_HEADER
program p
  use mpi_f08
  integer :: rank, ierr
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  call MPI_Finalize(ierr)
end program p
