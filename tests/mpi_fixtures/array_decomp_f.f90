! WI-019 fixture (Fortran, column-major): 4x4 Cartesian decomposition ("grid"); each rank owns a 4x3
! interior block (i fastest) with a 1-cell halo: u(0:5, 0:4), halo = -1. Value = 1000*gi + gj with
! gi = c0*4 + i - 1, gj = c1*3 + j - 1. Ranks park in MPI_Barrier (rank 0 sleeps first).
module fields
  integer, parameter :: nxl = 4, nyl = 3
  real(8) :: u(0:nxl+1, 0:nyl+1)
end module fields

program array_decomp_f
  use mpi
  use fields
  implicit none
  integer :: ierr, rank, grid, i, j, gi, gj
  integer :: dims(2), coords(2)
  logical :: periods(2)
  dims = (/4, 4/)
  periods = .false.
  call MPI_Init(ierr)
  call MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, .false., grid, ierr)
  call MPI_Comm_set_name(grid, 'grid', ierr)
  call MPI_Comm_rank(grid, rank, ierr)
  call MPI_Cart_coords(grid, rank, 2, coords, ierr)
  u = -1.0d0
  do j = 1, nyl
    do i = 1, nxl
      gi = coords(1) * nxl + i - 1
      gj = coords(2) * nyl + j - 1
      u(i, j) = 1000.0d0 * gi + gj
    end do
  end do
  if (rank == 0) call sleep(60)
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  call MPI_Finalize(ierr)
end program array_decomp_f
