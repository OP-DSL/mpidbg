! Send 16 integers into a 4-integer Recv (MPI_ERR_TRUNCATE) after the program installed MPI_ERRORS_ARE_FATAL itself,
! through the Fortran 77 entry point (BUG-017)
! BEGIN_MBB_HEADER
!  $ mpirun -np 2 ${EXE}
!  | ERROR: InvalidParam
! END_MBB_HEADER
program p
  use mpi
  integer :: rank, ierr, buf(16), st(MPI_STATUS_SIZE)
  buf = 0
  call MPI_Init(ierr)
  call MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL, ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  if (rank == 0) then
    call MPI_Send(buf, 16, MPI_INTEGER, 1, 0, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(buf, 4, MPI_INTEGER, 0, 0, MPI_COMM_WORLD, st, ierr) ! ERROR
  end if
  call MPI_Finalize(ierr)
end program p
