! Minimal Fortran MPI fixture compiled with 8-byte default INTEGER (-fdefault-integer-8 / -s integer64)
! to verify WI-099 pre-launch ABI refusal on 4-byte MPI_Fint installations.
program fortran_int8_check
  include 'mpif.h'
  integer :: ierr, rank
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Finalize(ierr)
end program fortran_int8_check
