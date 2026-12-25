/* WI-021 fixture: a C extension called from Python that calls MPI_Allreduce. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <mpi.h>

static PyObject *c_kernel(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    double in = 1.0, out = 0.0;
    MPI_Allreduce(&in, &out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); /* ALLREDUCE_LINE */
    return PyFloat_FromDouble(out);
}

static PyMethodDef methods[] = {{"c_kernel", c_kernel, METH_NOARGS, "allreduce"}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "cext", NULL, -1, methods};
PyMODINIT_FUNC PyInit_cext(void) {
    PyObject *m = PyModule_Create(&mod);
#ifdef Py_GIL_DISABLED
    if (m) {
        PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
    }
#endif
    return m;
}
