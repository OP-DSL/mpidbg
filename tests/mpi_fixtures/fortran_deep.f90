! WI-014 fixture: module globals, allocatable 2D/3D arrays with negative (halo) lower bounds,
! assumed-shape dummy arguments, pointer slices, and a NaN on rank 3 for cross-rank sparklines.
! Uses `include 'mpif.h'` (compiler-independent) so gfortran / ifx / nvfortran / crayftn can all
! build it against one MPI installation.
module halo_mod
  implicit none
  integer :: nx = 6, ny = 4
  real(8), allocatable :: u(:,:)            ! allocated as u(-1:nx+2, 0:ny+1)
  real(8), allocatable :: field3(:,:,:)     ! allocated as field3(0:2, -2:1, 1:3)
  real(8), allocatable, target :: line(:)
  real(8), pointer :: pview(:) => null()
  character(len=16) :: label = 'halo-exchange'
contains
  subroutine relax(a, rank, total)
    real(8), intent(in) :: a(:,:)            ! assumed shape: lbound 1 regardless of actual
    integer, intent(in) :: rank
    real(8), intent(out) :: total
    integer :: i, j
    total = 0.0d0
    do j = 1, size(a, 2)
      do i = 1, size(a, 1)
        total = total + a(i, j)
      end do
    end do
    total = total + 0.0d0 * rank             ! RELAX_LINE
  end subroutine relax
end module halo_mod

program fortran_deep
  use halo_mod
  use, intrinsic :: ieee_arithmetic
  implicit none
  include 'mpif.h'
  integer :: ierr, rank, nprocs, i, j, k
  real(8) :: total

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)

  allocate(u(-1:nx+2, 0:ny+1))
  allocate(field3(0:2, -2:1, 1:3))
  allocate(line(1:5))
  do j = 0, ny + 1
    do i = -1, nx + 2
      u(i, j) = rank * 100 + i * 10 + j
    end do
  end do
  field3 = 0.0d0
  field3(2, -2, 3) = rank + 0.5d0
  line = [(dble(k * rank), k = 1, 5)]
  pview => line(2:4)
  if (rank == 3) u(2, 1) = ieee_value(1.0d0, ieee_quiet_nan)

  call relax(u(1:nx, 1:ny), rank, total)

  call MPI_Barrier(MPI_COMM_WORLD, ierr)    ! DONE_LINE
  if (rank == 0) print *, 'fortran_deep done', nprocs, trim(label)
  deallocate(u, field3, line)
  call MPI_Finalize(ierr)
end program fortran_deep
