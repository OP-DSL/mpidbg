! Same as ip_truncate_fatal_f.f90 with `use mpi_f08`, which calls its own MPI_Comm_set_errhandler binding (BUG-017)
! BEGIN_MBB_HEADER
!  $ mpirun -np 2 ${EXE}
!  | ERROR: InvalidParam
! END_MBB_HEADER
program p
  use mpi_f08
  integer :: rank, ierr, buf(16)
  buf = 0
  call MPI_Init(ierr)
  call MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL, ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  if (rank == 0) then
    call MPI_Send(buf, 16, MPI_INTEGER, 1, 0, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(buf, 4, MPI_INTEGER, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr) ! ERROR
  end if
  call MPI_Finalize(ierr)
end program p
