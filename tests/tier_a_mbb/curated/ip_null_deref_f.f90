! Rank 1 writes through a nullified pointer: SIGSEGV in a Fortran program built with default gfortran flags, where
! libgfortran installs its own fatal-signal handlers before MPI_Init (BUG-021: the run used to be reported as completed)
! BEGIN_MBB_HEADER
!  $ mpirun -np 2 ${EXE}
!  | ERROR: InvalidParam
! END_MBB_HEADER
program p
  use mpi
  integer :: rank, ierr
  integer, pointer :: q(:)
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  nullify(q)
  if (rank == 1) q(3) = 7 ! ERROR
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  call MPI_Finalize(ierr)
end program p
