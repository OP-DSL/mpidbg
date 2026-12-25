! Fortran (`use mpi`) MPI message-queue, collective, RMA, persistent, and MPI-IO fixture (WI-092, WI-099).
! Modes (argv[1]):
!   deadlock                  - pairwise MPI_Recv before MPI_Send -> wait-for cycle 0 -> 1 -> 0
!   incomplete_coll           - rank 0 skips MPI_Barrier while other ranks block in MPI_Barrier
!   coll_site                 - last rank skips first MPI_Allreduce -> COLLECTIVE CALL-SITE MISMATCH
!   probe_deadlock            - pairwise MPI_Probe (with MPI_STATUS_IGNORE) before send -> DEADLOCK
!   sendrecv_replace_deadlock - mismatched tags in MPI_Sendrecv_replace -> DEADLOCK
!   scan_incomplete           - rank 0 skips MPI_Scan -> INCOMPLETE COLLECTIVE
!   exscan_mismatch           - rank 0 uses MPI_MAX while others use MPI_SUM in MPI_Exscan
!   redscat_incomplete        - rank 0 skips MPI_Reduce_scatter_block -> INCOMPLETE COLLECTIVE
!   file_io_incomplete        - rank 0 skips MPI_File_write_at_all (path in argv[2]) -> INCOMPLETE COLLECTIVE
!   rma_bad_target            - rank 0 calls MPI_Put with invalid target rank 999 -> argcheck trap
!   persist_deadlock          - MPI_Recv_init + MPI_Start + MPI_Wait deadlock
!   comm_check                - creates dup/cart comms and RMA window, then blocks in MPI_Recv for inspection
!   valid                     - clean run exercising all wrapped families + MPI_STATUS_IGNORE + MPI_IN_PLACE + Wait/Test
program fortran_msgq_bugs
  use mpi
  implicit none
  integer :: rank, nprocs, ierr, partner, prev, val, total, sbuf, rbuf, nargs
  integer :: reqs(2), statuses(MPI_STATUS_SIZE, 2), st(MPI_STATUS_SIZE), req_t, req_w
  integer :: dupc, splitc, cartc, subc, fh, win, int_sz
  integer :: dims(1), rcnts(4), svec(4), agbuf(4), winbuf(4), rma_val, acc_val
  logical :: periods(1), remain(1), flag
  integer(MPI_ADDRESS_KIND) :: win_sz, disp
  integer(MPI_OFFSET_KIND) :: foff
  character(len=32) :: mode
  character(len=256) :: io_path

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)

  mode = 'valid'
  io_path = ''
  nargs = command_argument_count()
  if (nargs >= 1) call get_command_argument(1, mode)
  if (nargs >= 2) call get_command_argument(2, io_path)

  if (trim(mode) == 'deadlock') then
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Recv(rbuf, 1, MPI_INTEGER, partner, 5, MPI_COMM_WORLD, st, ierr)
        call MPI_Send(rank, 1, MPI_INTEGER, partner, 5, MPI_COMM_WORLD, ierr)
     end if
  else if (trim(mode) == 'incomplete_coll') then
     if (rank /= 0) then
        call MPI_Barrier(MPI_COMM_WORLD, ierr)
     end if
     if (rank == 0) then
        call MPI_Recv(rbuf, 1, MPI_INTEGER, 1, 99, MPI_COMM_WORLD, st, ierr)
     end if
  else if (trim(mode) == 'coll_site') then
     val = rank + 1
     if (rank < nprocs - 1) then
        call MPI_Allreduce(val, total, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     end if
     call MPI_Allreduce(val, total, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
  else if (trim(mode) == 'probe_deadlock') then
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Probe(partner, 21, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
        call MPI_Recv(rbuf, 1, MPI_INTEGER, partner, 21, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
        call MPI_Send(rank, 1, MPI_INTEGER, partner, 21, MPI_COMM_WORLD, ierr)
     end if
  else if (trim(mode) == 'sendrecv_replace_deadlock') then
     partner = ieor(rank, 1)
     sbuf = rank + 1
     if (partner < nprocs) then
        if (rank == 0) then
           call MPI_Sendrecv_replace(sbuf, 1, MPI_INTEGER, partner, 31, partner, 31, &
                                     MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
        else
           call MPI_Sendrecv_replace(sbuf, 1, MPI_INTEGER, partner, 32, partner, 32, &
                                     MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
        end if
     end if
  else if (trim(mode) == 'scan_incomplete') then
     val = rank + 1
     if (rank /= 0) then
        call MPI_Scan(val, total, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     else
        call MPI_Recv(rbuf, 1, MPI_INTEGER, 1, 98, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
     end if
  else if (trim(mode) == 'exscan_mismatch') then
     val = rank + 1
     total = 0
     if (rank == 0) then
        call MPI_Exscan(val, total, 1, MPI_INTEGER, MPI_MAX, MPI_COMM_WORLD, ierr)
     else
        call MPI_Exscan(val, total, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     end if
  else if (trim(mode) == 'redscat_incomplete') then
     svec = rank + 1
     if (rank /= 0) then
        call MPI_Reduce_scatter_block(svec, val, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     else
        call MPI_Recv(rbuf, 1, MPI_INTEGER, 1, 97, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
     end if
  else if (trim(mode) == 'file_io_incomplete') then
     call MPI_File_open(MPI_COMM_WORLD, trim(io_path), MPI_MODE_CREATE + MPI_MODE_RDWR, &
                        MPI_INFO_NULL, fh, ierr)
     call MPI_Type_size(MPI_INTEGER, int_sz, ierr)
     foff = int(rank, MPI_OFFSET_KIND) * int(int_sz, MPI_OFFSET_KIND)
     val = rank + 100
     if (rank /= 0) then
        call MPI_File_write_at_all(fh, foff, val, 1, MPI_INTEGER, MPI_STATUS_IGNORE, ierr)
     else
        call MPI_Recv(rbuf, 1, MPI_INTEGER, 1, 96, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
     end if
     call MPI_File_close(fh, ierr)
  else if (trim(mode) == 'rma_bad_target') then
     call MPI_Type_size(MPI_INTEGER, int_sz, ierr)
     winbuf = rank
     win_sz = int(4 * int_sz, MPI_ADDRESS_KIND)
     call MPI_Win_create(winbuf, win_sz, int_sz, MPI_INFO_NULL, MPI_COMM_WORLD, win, ierr)
     call MPI_Win_set_name(win, 'f90_win', ierr)
     call MPI_Win_fence(0, win, ierr)
     if (rank == 0) then
        rma_val = 42
        disp = 0
        call MPI_Put(rma_val, 1, MPI_INTEGER, 999, disp, 1, MPI_INTEGER, win, ierr)
     end if
     call MPI_Win_fence(0, win, ierr)
     call MPI_Win_free(win, ierr)
  else if (trim(mode) == 'persist_deadlock') then
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Recv_init(rbuf, 1, MPI_INTEGER, partner, 41, MPI_COMM_WORLD, reqs(1), ierr)
        call MPI_Send_init(sbuf, 1, MPI_INTEGER, partner, 41, MPI_COMM_WORLD, reqs(2), ierr)
        call MPI_Start(reqs(1), ierr)
        call MPI_Wait(reqs(1), MPI_STATUS_IGNORE, ierr)
        call MPI_Request_free(reqs(1), ierr)
        call MPI_Request_free(reqs(2), ierr)
     end if
  else if (trim(mode) == 'gather_inplace_hang') then
     ! Root gathers in place (sendcount 0, MPI_DATATYPE_NULL), the others send one INTEGER, and the last
     ! rank never joins: an incomplete MPI_Gather, but not a parameter mismatch, unless the tracker fails
     ! to recognise the Fortran MPI_IN_PLACE sentinel (PR 17 review: never recognised on MPICH).
     agbuf = rank
     if (rank == nprocs - 1) then
        call MPI_Recv(rbuf, 1, MPI_INTEGER, 0, 98, MPI_COMM_WORLD, st, ierr)
     else if (rank == 0) then
        call MPI_Gather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, agbuf, 1, MPI_INTEGER, 0, &
                        MPI_COMM_WORLD, ierr)
     else
        call MPI_Gather(rank, 1, MPI_INTEGER, agbuf, 1, MPI_INTEGER, 0, MPI_COMM_WORLD, ierr)
     end if
  else if (trim(mode) == 'comm_check') then
     call MPI_Comm_dup(MPI_COMM_WORLD, dupc, ierr)
     call MPI_Comm_set_name(dupc, 'f90_dup', ierr)
     dims(1) = nprocs
     periods(1) = .false.
     call MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, .false., cartc, ierr)
     call MPI_Type_size(MPI_INTEGER, int_sz, ierr)
     winbuf = rank
     win_sz = int(4 * int_sz, MPI_ADDRESS_KIND)
     call MPI_Win_create(winbuf, win_sz, int_sz, MPI_INFO_NULL, dupc, win, ierr)
     call MPI_Win_set_name(win, 'f90_win', ierr)
     call MPI_Barrier(dupc, ierr)
     partner = ieor(rank, 1)
     if (partner < nprocs) then
        call MPI_Recv(rbuf, 1, MPI_INTEGER, partner, 55, dupc, MPI_STATUS_IGNORE, ierr)
     end if
     call MPI_Win_free(win, ierr)
     call MPI_Comm_free(cartc, ierr)
     call MPI_Comm_free(dupc, ierr)
  else
     ! Valid Fortran MPI program exercising every wrapped family + MPI_STATUS_IGNORE + MPI_IN_PLACE + Wait/Test
     partner = mod(rank + 1, nprocs)
     prev = mod(rank + nprocs - 1, nprocs)
     sbuf = rank + 10
     rbuf = -1

     ! 1. Nonblocking Isend/Irecv + Waitall (real statuses)
     call MPI_Irecv(rbuf, 1, MPI_INTEGER, prev, 7, MPI_COMM_WORLD, reqs(1), ierr)
     call MPI_Isend(sbuf, 1, MPI_INTEGER, partner, 7, MPI_COMM_WORLD, reqs(2), ierr)
     call MPI_Waitall(2, reqs, statuses, ierr)

     ! 2. MPI_Wait + MPI_Test + MPI_STATUS_IGNORE + MPI_Probe
     call MPI_Isend(sbuf, 1, MPI_INTEGER, partner, 71, MPI_COMM_WORLD, req_t, ierr)
     call MPI_Probe(prev, 71, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
     call MPI_Irecv(rbuf, 1, MPI_INTEGER, prev, 71, MPI_COMM_WORLD, req_w, ierr)
     call MPI_Wait(req_w, MPI_STATUS_IGNORE, ierr)
     flag = .false.
     do while (.not. flag)
        call MPI_Test(req_t, flag, MPI_STATUS_IGNORE, ierr)
     end do

     ! 3. Sendrecv + Sendrecv_replace (with MPI_STATUS_IGNORE)
     call MPI_Sendrecv(sbuf, 1, MPI_INTEGER, partner, 8, &
                       rbuf, 1, MPI_INTEGER, prev, 8, &
                       MPI_COMM_WORLD, st, ierr)
     call MPI_Sendrecv_replace(rbuf, 1, MPI_INTEGER, partner, 9, prev, 9, &
                               MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)

     ! 4. Persistent requests: Send_init + Recv_init + Startall + Waitall(MPI_STATUSES_IGNORE) + Request_free
     call MPI_Recv_init(rbuf, 1, MPI_INTEGER, prev, 10, MPI_COMM_WORLD, reqs(1), ierr)
     call MPI_Send_init(sbuf, 1, MPI_INTEGER, partner, 10, MPI_COMM_WORLD, reqs(2), ierr)
     call MPI_Startall(2, reqs, ierr)
     call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE, ierr)
     call MPI_Request_free(reqs(1), ierr)
     call MPI_Request_free(reqs(2), ierr)

     ! 5. Collectives: MPI_IN_PLACE (Allreduce + Allgather), Scan, Exscan, Reduce_scatter, Reduce_scatter_block
     val = rbuf
     call MPI_Allreduce(MPI_IN_PLACE, val, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     agbuf = 0
     agbuf(rank + 1) = rank + 1
     call MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, agbuf, 1, MPI_INTEGER, MPI_COMM_WORLD, ierr)
     call MPI_Scan(rank + 1, total, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     call MPI_Exscan(rank + 1, rbuf, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     svec = 1
     rcnts = 1
     call MPI_Reduce_scatter(svec, rbuf, rcnts, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
     call MPI_Reduce_scatter_block(svec, rbuf, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)

     ! 6. Communicator constructors + Cartesian topology
     call MPI_Comm_dup(MPI_COMM_WORLD, dupc, ierr)
     call MPI_Comm_set_name(dupc, 'f90_dup', ierr)
     call MPI_Comm_split(MPI_COMM_WORLD, mod(rank, 2), rank, splitc, ierr)
     dims(1) = nprocs
     periods(1) = .false.
     call MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, .false., cartc, ierr)
     remain(1) = .true.
     call MPI_Cart_sub(cartc, remain, subc, ierr)

     ! 7. One-sided RMA
     call MPI_Type_size(MPI_INTEGER, int_sz, ierr)
     winbuf = rank + 1
     win_sz = int(4 * int_sz, MPI_ADDRESS_KIND)
     call MPI_Win_create(winbuf, win_sz, int_sz, MPI_INFO_NULL, MPI_COMM_WORLD, win, ierr)
     call MPI_Win_set_name(win, 'f90_win', ierr)
     call MPI_Win_fence(0, win, ierr)
     disp = 0
     rma_val = rank + 100
     call MPI_Put(rma_val, 1, MPI_INTEGER, partner, disp, 1, MPI_INTEGER, win, ierr)
     call MPI_Win_fence(0, win, ierr)
     call MPI_Get(rma_val, 1, MPI_INTEGER, prev, disp, 1, MPI_INTEGER, win, ierr)
     acc_val = 1
     call MPI_Accumulate(acc_val, 1, MPI_INTEGER, partner, disp, 1, MPI_INTEGER, MPI_SUM, win, ierr)
     call MPI_Win_fence(0, win, ierr)
     call MPI_Win_free(win, ierr)

     ! 8. Collective MPI-IO (when temp file path supplied in argv[2])
     if (len_trim(io_path) > 0) then
        call MPI_File_open(MPI_COMM_WORLD, trim(io_path), MPI_MODE_CREATE + MPI_MODE_RDWR, &
                           MPI_INFO_NULL, fh, ierr)
        foff = int(rank, MPI_OFFSET_KIND) * int(int_sz, MPI_OFFSET_KIND)
        call MPI_File_write_at_all(fh, foff, sbuf, 1, MPI_INTEGER, MPI_STATUS_IGNORE, ierr)
        call MPI_File_read_at_all(fh, foff, rbuf, 1, MPI_INTEGER, MPI_STATUS_IGNORE, ierr)
        call MPI_File_write_all(fh, sbuf, 1, MPI_INTEGER, MPI_STATUS_IGNORE, ierr)
        call MPI_File_read_all(fh, rbuf, 1, MPI_INTEGER, MPI_STATUS_IGNORE, ierr)
        call MPI_File_close(fh, ierr)
     end if

     call MPI_Comm_free(subc, ierr)
     call MPI_Comm_free(cartc, ierr)
     call MPI_Comm_free(splitc, ierr)
     call MPI_Comm_free(dupc, ierr)
     call MPI_Barrier(MPI_COMM_WORLD, ierr)
     if (rank == 0) write(*, '(A,I0)') 'fortran_msgq_valid total=', val
  end if

  call MPI_Finalize(ierr)
end program fortran_msgq_bugs
