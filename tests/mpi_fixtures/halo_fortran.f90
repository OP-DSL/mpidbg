module solver_mod
    use mpi
    implicit none
    integer :: global_step = 0
    real(8) :: viscosity = 0.125d0
contains
    subroutine halo_step(u, nx, ny, rank, nprocs)
        integer, intent(in) :: nx, ny, rank, nprocs
        real(8), allocatable, intent(inout) :: u(:,:)
        integer :: left, right, ierr, j
        real(8), allocatable :: send_right(:), recv_left(:)

        global_step = global_step + 1
        left  = mod(rank + nprocs - 1, nprocs)
        right = mod(rank + 1, nprocs)

        allocate(send_right(ny), recv_left(ny))
        do j = 1, ny
            send_right(j) = u(nx, j)
        end do

        call MPI_Sendrecv(send_right, ny, MPI_DOUBLE_PRECISION, right, 200 + global_step, &
                          recv_left,  ny, MPI_DOUBLE_PRECISION, left,  200 + global_step, &
                          MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)

        do j = 1, ny
            u(0, j) = recv_left(j)
            u(1:nx, j) = u(1:nx, j) + viscosity * u(0, j) * 0.01d0
        end do
        deallocate(send_right, recv_left)
    end subroutine halo_step
end module solver_mod

program halo_fortran
    use mpi
    use solver_mod
    implicit none

    integer :: ierr, rank, nprocs, nx, ny, i, j, step
    real(8), allocatable :: u(:,:)
    real(8) :: local_sum, total_sum

    call MPI_Init(ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
    call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)

    nx = 8
    ny = 6
    ! Non-1 lower bounds (ghost/halo cells 0..nx+1 and -1..ny+2) to stress Fortran DWARF descriptors
    allocate(u(0:nx+1, -1:ny+2))
    u = 0.0d0
    do j = 1, ny
        do i = 1, nx
            u(i, j) = dble(rank * 100 + j * 10 + i)
        end do
    end do

    do step = 1, 3
        call halo_step(u, nx, ny, rank, nprocs)
    end do

    local_sum = sum(u(1:nx, 1:ny))
    call MPI_Reduce(local_sum, total_sum, 1, MPI_DOUBLE_PRECISION, MPI_SUM, 0, MPI_COMM_WORLD, ierr)

    if (rank == 0) then
        write(*, '(A,I0,A,I0,A,F14.4)') 'halo_fortran OK: nprocs=', nprocs, &
            ' steps=', global_step, ' total_sum=', total_sum
    end if

    deallocate(u)
    call MPI_Finalize(ierr)
end program halo_fortran
