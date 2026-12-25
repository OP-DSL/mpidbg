"""BUG-028 fixture: C code (`sorted`) calls back into Python, so the interpreter is entered twice on the C stack."""
import time
from mpi4py import MPI


class Key:
    def __lt__(self, other):
        time.sleep(30)  # NESTED_SLEEP_LINE
        return False


def run():
    return sorted([Key(), Key()])  # NESTED_CALL_LINE


if __name__ == "__main__":
    MPI.COMM_WORLD.Barrier()
    run()  # NESTED_MODULE_LINE
