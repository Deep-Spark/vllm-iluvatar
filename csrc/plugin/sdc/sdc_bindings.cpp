// SPDX-License-Identifier: Apache-2.0
#include <Python.h>

#include <exception>

#include "sdc_check.h"

namespace {

PyObject* scan(PyObject*, PyObject* args) {
  int device;
  int sources;
  const char* expected_pci;
  if (!PyArg_ParseTuple(args, "iis", &device, &sources, &expected_pci)) {
    return nullptr;
  }
  if (sources < 1) {
    PyErr_SetString(PyExc_ValueError, "sources must be positive");
    return nullptr;
  }
  try {
    const auto fault = ixsdc::check_fit500(device, sources, expected_pci);
    if (fault.empty()) {
      Py_RETURN_NONE;
    }
    return PyUnicode_FromString(fault.c_str());
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
}

PyMethodDef methods[] = {
    {"scan", scan, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_sdc_check", nullptr, -1, methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__sdc_check() { return PyModule_Create(&module); }
