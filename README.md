# LEoPart-x

![](https://github.com/LEoPart-project/leopart-x/actions/workflows/ccpp.yml/badge.svg)
[![nightly](https://github.com/LEoPart-project/leopart-x/actions/workflows/nightly.yml/badge.svg)](https://github.com/LEoPart-project/leopart-x/actions/workflows/nightly.yml)

LEoPart-x (Lagrangian-Eulerian on Particles): particles for the finite
element library [DOLFINx](https://github.com/FEniCS/dolfinx).

LEoPart-x moves particles through a mesh, in parallel. It enables
transfer of particle data to finite element functions and finite element
functions to particle data.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/LEoPart-project/leopart-x/assets/hero.gif" width="100%" alt="An image carried by particles in a swirling flow, and back"><br>
      <a href="demo/demo_image/demo_image.py">Particles carry data</a>
    </td>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/LEoPart-project/leopart-x/assets/parallel.gif" width="100%" alt="Particles coloured by the process they started on, crossing between four processes"><br>
      <a href="demo/demo_particle-io.py">across MPI processes</a>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="https://raw.githubusercontent.com/LEoPart-project/leopart-x/assets/projection.gif" width="100%" alt="A field of the particles beside its projection onto a finite element function"><br>
      <a href="demo/demo_advection-l2-projection.py">Particle fields become finite element functions and finite element functions become particle fields</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/LEoPart-project/leopart-x/assets/bounded.png" width="100%" alt="A slice of a projection with and without bounds"><br>
      <a href="demo/demo_advection-l2-projection.py">within bounds</a>
    </td>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/LEoPart-project/leopart-x/assets/conservation.png" width="100%" alt="The change of mass of two projections over time"><br>
      <a href="demo/demo_advection-pde-projection.py">conserving mass</a>
    </td>
  </tr>
</table>

```python
from mpi4py import MPI
import numpy as np
import dolfinx
import leopart

mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)

# Particles, 15 to a cell, carrying a field
x, cells = leopart.generation.mesh_fill(mesh, 15)
particles = leopart.Particles(mesh.comm, np.c_[x, np.zeros(len(x))], cells)
phi_p = particles.add_field("phi", ())
phi_p.interpolate(lambda x: np.sin(np.pi * x[0]))

# Move them with a velocity field
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
u = dolfinx.fem.Function(V)
u.interpolate(lambda x: (np.sin(np.pi * x[0]) * np.cos(np.pi * x[1]),
                         -np.cos(np.pi * x[0]) * np.sin(np.pi * x[1])))
tableau = leopart.advect.tableaus.order2.explicit_midpoint()
tableau.check_and_create_fields(particles)
trees = leopart.relocate.create_relocation_trees(mesh)
leopart.advect.rk(mesh, *trees, particles, tableau, lambda t: u, 0.0, 0.1)

# Project the field onto a finite element function
phi = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 1)))
leopart.transfer.transfer_to_function(phi, particles, phi_p)
```

## Install

In a [DOLFINx `v0.11.0`](https://github.com/FEniCS/dolfinx/releases/tag/v0.11.0)
Docker container:

```bash
docker run -ti dolfinx/dolfinx:v0.11.0
git clone https://github.com/LEoPart-project/leopart-x.git
pip3 install --no-build-isolation ./leopart-x
```

Elsewhere, LEoPart-x needs:

- [Python](https://www.python.org/) >= 3.11
- [DOLFINx](https://github.com/FEniCS/dolfinx) 0.11 (C++ library and Python
  interface) and [Basix](https://github.com/FEniCS/basix)
- [nanobind](https://github.com/wjakob/nanobind) and
  [scikit-build-core](https://github.com/scikit-build/scikit-build-core)
  (build only)

Build without build isolation, as above, so that LEoPart-x uses the
nanobind that DOLFINx's Python interface was built with, and DOLFINx
objects can be passed to it.

## Test

```bash
cd test
python3 -m pytest .
mpirun -np 2 python3 -m pytest .
```

## Documentation

- The [demos](demo/) show the library in use, and document themselves.
- The Python modules are documented in their docstrings:
  `python3 -c "import leopart.forms; help(leopart.forms)"`
- Run `doxygen` in `doc/` to build the documentation of the C++ interface.

## Citing

<details>
<summary>LEoPart: A particle library for FEniCS</summary>

```
@article{Maljaars2020,
    author = {Maljaars, Jakob M. and Richardson, Chris N. and Sime, Nathan},
    doi = {10.1016/j.camwa.2020.04.023},
    issn = {0898-1221},
    journal = {Computers \& Mathematics with Applications},
    volume = {81},
    pages = {289--315},
    title = {{LEoPart: A particle library for FEniCS}},
    year = {2021}
}
```

</details>

<details>
<summary>PDE-constrained projection</summary>

```
@article{Maljaars2019,
  author = {Maljaars, Jakob M. and Labeur, Robert Jan and Trask, Nathaniel and Sulsky, Deborah},
  doi = {10.1016/J.CMA.2019.01.028},
  issn = {0045-7825},
  journal = {Comput. Methods Appl. Mech. Eng.},
  month = {jan},
  pages = {443--465},
  publisher = {North-Holland},
  title = {{Conservative, high-order particle-mesh scheme with applications to advection-dominated flows}},
  volume = {348},
  year = {2019}
}
```

</details>

<sub>Leopard image by Mark Kent, [CC BY-SA 2.0](https://www.flickr.com/photos/31343702@N06/5710239437).</sub>
