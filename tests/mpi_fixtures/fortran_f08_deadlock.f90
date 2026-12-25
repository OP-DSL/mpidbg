! Fortran 2008 (`use mpi_f08`) message-queue, communicator, RMA, persistent, and MPI-IO fixture (WI-092, WI-099).
program fortran_f08_deadlock
  use mpi_f08
  use iso_c_binding, only: c_ptr, c_f_pointer
  implicit none
  integer :: rank, nprocs, partner, prev, sbuf, rbuf, total, nargs, int_sz, rma_val, acc_val
  integer :: agbuf(4), svec(4), winbuf(4), dims(1)
  logical :: periods(1), flag
  integer(MPI_ADDRESS_KIND) :: win_sz, disp
  integer(MPI_OFFSET_KIND) :: foff
  type(MPI_Status) :: st
  type(MPI_Request) :: reqs(2), req_t, req_w
  type(MPI_Comm) :: dupc, splitc, cartc
  type(MPI_Win) :: win, awin
  type(MPI_File) :: fh
  type(c_ptr) :: baseptr
  character(len=32) :: mode
  character(len=256) :: io_path

  call MPI_Init()
  call MPI_Comm_rank(MPI_COMM_WORLD, rank)
  call MPI_Comm_size(MPI_COMM_WORLD, nprocs)

  mode = 'valid'
  io_path = ''
  nargs = command_argument_count()
  if (nargs >= 1) call get_command_argument(1, mode)
  if (nargs >= 2) call get_command_argument(2, io_path)

  if (trim(mode) == 'deadlock') then
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Recv(rbuf, 1, MPI_INTEGER, partner, 11, MPI_COMM_WORLD, st)
        call MPI_Send(rank, 1, MPI_INTEGER, partner, 11, MPI_COMM_WORLD)
     end if
  else if (trim(mode) == 'persist_deadlock') then
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Recv_init(rbuf, 1, MPI_INTEGER, partner, 42, MPI_COMM_WORLD, reqs(1))
        call MPI_Send_init(sbuf, 1, MPI_INTEGER, partner, 42, MPI_COMM_WORLD, reqs(2))
        call MPI_Start(reqs(1))
        call MPI_Wait(reqs(1), MPI_STATUS_IGNORE)
        call MPI_Request_free(reqs(1))
        call MPI_Request_free(reqs(2))
     end if
  else if (trim(mode) == 'rma_bad_target') then
     call MPI_Type_size(MPI_INTEGER, int_sz)
     win_sz = int(4 * int_sz, MPI_ADDRESS_KIND)
     call MPI_Win_allocate(win_sz, int_sz, MPI_INFO_NULL, MPI_COMM_WORLD, baseptr, awin)
     call MPI_Win_set_name(awin, 'f08_win')
     call MPI_Win_fence(0, awin)
     if (rank == 0) then
        rma_val = 7
        disp = 0
        call MPI_Put(rma_val, 1, MPI_INTEGER, 999, disp, 1, MPI_INTEGER, awin)
     end if
     call MPI_Win_fence(0, awin)
     call MPI_Win_free(awin)
  else if (trim(mode) == 'comm_check') then
     call MPI_Comm_dup(MPI_COMM_WORLD, dupc)
     call MPI_Comm_set_name(dupc, 'f08_dup')
     dims(1) = nprocs
     periods(1) = .false.
     call MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, .false., cartc)
     call MPI_Type_size(MPI_INTEGER, int_sz)
     win_sz = int(4 * int_sz, MPI_ADDRESS_KIND)
     call MPI_Win_allocate(win_sz, int_sz, MPI_INFO_NULL, dupc, baseptr, awin)
     call MPI_Win_set_name(awin, 'f08_win')
     call MPI_Barrier(dupc)
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Recv(rbuf, 1, MPI_INTEGER, partner, 56, dupc, MPI_STATUS_IGNORE)
     end if
     call MPI_Win_free(awin)
     call MPI_Comm_free(cartc)
     call MPI_Comm_free(dupc)
  else
     partner = mod(rank + 1, nprocs)
     prev = mod(rank + nprocs - 1, nprocs)
     sbuf = rank + 1

     ! 1. Sendrecv with real type(MPI_Status) (exercises MPI_Status_f082c) + Sendrecv_replace with MPI_STATUS_IGNORE
     call MPI_Sendrecv(sbuf, 1, MPI_INTEGER, partner, 12, &
                       rbuf, 1, MPI_INTEGER, prev, 12, &
                       MPI_COMM_WORLD, st)
     call MPI_Sendrecv_replace(rbuf, 1, MPI_INTEGER, partner, 13, prev, 13, &
                               MPI_COMM_WORLD, MPI_STATUS_IGNORE)

     ! 2. Isend/Irecv + Probe + Wait(type(MPI_Status)) + Test(MPI_STATUS_IGNORE)
     call MPI_Isend(sbuf, 1, MPI_INTEGER, partner, 14, MPI_COMM_WORLD, req_t)
     call MPI_Probe(prev, 14, MPI_COMM_WORLD, st)
     call MPI_Irecv(rbuf, 1, MPI_INTEGER, prev, 14, MPI_COMM_WORLD, req_w)
     call MPI_Wait(req_w, st)
     flag = .false.
     do while (.not. flag)
        call MPI_Test(req_t, flag, MPI_STATUS_IGNORE)
     end do

     ! 3. Persistent requests + Startall + Waitall(MPI_STATUSES_IGNORE) + Request_free
     call MPI_Recv_init(rbuf, 1, MPI_INTEGER, prev, 15, MPI_COMM_WORLD, reqs(1))
     call MPI_Send_init(sbuf, 1, MPI_INTEGER, partner, 15, MPI_COMM_WORLD, reqs(2))
     call MPI_Startall(2, reqs)
     call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE)
     call MPI_Request_free(reqs(1))
     call MPI_Request_free(reqs(2))

     ! 4. Collectives: MPI_IN_PLACE (Allgather + Allreduce), Scan, Exscan, Reduce_scatter_block
     call MPI_Allreduce(rbuf, total, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD)
     agbuf = 0
     agbuf(rank + 1) = rank + 1
     call MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, agbuf, 1, MPI_INTEGER, MPI_COMM_WORLD)
     call MPI_Scan(rank + 1, rbuf, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD)
     call MPI_Exscan(rank + 1, rbuf, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD)
     svec = 1
     call MPI_Reduce_scatter_block(svec, rbuf, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD)

     ! 5. _f08 communicator constructors
     call MPI_Comm_dup(MPI_COMM_WORLD, dupc)
     call MPI_Comm_set_name(dupc, 'f08_dup')
     call MPI_Comm_split(MPI_COMM_WORLD, mod(rank, 2), rank, splitc)
     dims(1) = nprocs
     periods(1) = .false.
     call MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, .false., cartc)

     ! 6. One-sided RMA (Win_create + Win_allocate + Put/Get/Accumulate)
     call MPI_Type_size(MPI_INTEGER, int_sz)
     winbuf = rank + 1
     win_sz = int(4 * int_sz, MPI_ADDRESS_KIND)
     call MPI_Win_create(winbuf, win_sz, int_sz, MPI_INFO_NULL, MPI_COMM_WORLD, win)
     call MPI_Win_set_name(win, 'f08_cwin')
     call MPI_Win_fence(0, win)
     disp = 0
     rma_val = rank + 10
     call MPI_Put(rma_val, 1, MPI_INTEGER, partner, disp, 1, MPI_INTEGER, win)
     call MPI_Win_fence(0, win)
     call MPI_Get(rma_val, 1, MPI_INTEGER, prev, disp, 1, MPI_INTEGER, win)
     acc_val = 1
     call MPI_Accumulate(acc_val, 1, MPI_INTEGER, partner, disp, 1, MPI_INTEGER, MPI_SUM, win)
     call MPI_Win_fence(0, win)
     call MPI_Win_free(win)

     call MPI_Win_allocate(win_sz, int_sz, MPI_INFO_NULL, dupc, baseptr, awin)
     call MPI_Win_set_name(awin, 'f08_awin')
     call MPI_Win_free(awin)

     ! 7. Collective MPI-IO (when path passed in argv[2])
     if (len_trim(io_path) > 0) then
        call MPI_File_open(MPI_COMM_WORLD, trim(io_path), MPI_MODE_CREATE + MPI_MODE_RDWR, &
                           MPI_INFO_NULL, fh)
        foff = int(rank, MPI_OFFSET_KIND) * int(int_sz, MPI_OFFSET_KIND)
        call MPI_File_write_at_all(fh, foff, sbuf, 1, MPI_INTEGER, MPI_STATUS_IGNORE)
        call MPI_File_read_at_all(fh, foff, rbuf, 1, MPI_INTEGER, MPI_STATUS_IGNORE)
        call MPI_File_close(fh)
     end if

     call MPI_Comm_free(cartc)
     call MPI_Comm_free(splitc)
     call MPI_Comm_free(dupc)
     call MPI_Barrier(MPI_COMM_WORLD)
     if (rank == 0) write(*, '(A,I0)') 'fortran_f08_valid total=', total
  end if

  call MPI_Finalize()
end program fortran_f08_deadlock
