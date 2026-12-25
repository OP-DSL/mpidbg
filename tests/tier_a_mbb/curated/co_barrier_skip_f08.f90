! BEGIN_MBB_HEADER
!  $ mpirun -np 4 ${EXE}
!  | ERROR: CallOrdering
! END_MBB_HEADER
program p
  use mpi_f08
  integer :: rank, ierr, v
  v = 1
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  if (rank < 2) then
    call MPI_Barrier(MPI_COMM_WORLD, ierr) ! ERROR
  else
    call MPI_Recv(v, 1, MPI_INTEGER, 0, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
  call MPI_Finalize(ierr)
end program p
