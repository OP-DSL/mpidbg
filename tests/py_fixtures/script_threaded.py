"""WI-097 fixture: free-threaded CPython 3.14t worker thread exercising co_tlbc (tlbc_index > 0)."""
import sys
import threading
import time
from mpi4py import MPI


def worker_inner(tag):
    # Several lines before sleep so co_tlbc instruction offset MUST be exact
    # (if co_tlbc pointer math were wrong, line would fall back to firstlineno = 8).
    acc = 0
    for i in range(10):
        acc += i * tag
    time.sleep(5)  # WORKER_SLEEP_LINE
    return acc


def worker_entry(ready, tag):
    ready.set()
    worker_inner(tag)  # WORKER_CALL_LINE
    # A statement after the call: an instruction offset that overshoots the call maps here, not to the
    # call line, so the WORKER_CALL_LINE check can fail (PR 17 review).
    ready.clear()


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    assert not sys._is_gil_enabled(), "expected free-threaded CPython with GIL disabled"
    ready = threading.Event()
    t = threading.Thread(target=worker_entry, args=(ready, comm.Get_rank() + 1))
    t.start()
    ready.wait()
    time.sleep(5)
    t.join()
