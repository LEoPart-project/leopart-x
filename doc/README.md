# Documentation

LEoPart-x (**L**agrangian-**E**ulerian **o**n **Part**icles-x) integrates
particle functionality into the open-source finite element library
[DOLFINx](https://github.com/FEniCS/dolfinx), a component of
[the FEniCS project](https://fenicsproject.org). It is developed and
tested against
[DOLFINx `v0.11.0`](https://github.com/FEniCS/dolfinx/releases/tag/v0.11.0).

The Python modules are documented in their docstrings, and their
arguments' types in their signatures:

```bash
python3 -c "import leopart.forms; help(leopart.forms)"
```

Run `doxygen` in this directory to build documentation for the C++
interface. The [demos](../demo/README.md) show the library in use.

## Dependencies

- [Python](https://www.python.org/) >= 3.11
- [DOLFINx](https://github.com/FEniCS/dolfinx) 0.11 (C++ library and Python
  interface)
- [Basix](https://github.com/FEniCS/basix)
- [nanobind](https://github.com/wjakob/nanobind) and
  [scikit-build-core](https://github.com/scikit-build/scikit-build-core)
  (build only)

## Installation

LEoPart-x must be built with the same nanobind version as DOLFINx's Python
interface so that DOLFINx objects (meshes, functions, ...) can be passed to
LEoPart-x. Build without build isolation, against the nanobind and
scikit-build-core already installed alongside DOLFINx:

```bash
pip3 install --no-build-isolation .
```

## Running the tests

```bash
cd test
python3 -m pytest .
mpirun -np 2 python3 -m pytest .
```
