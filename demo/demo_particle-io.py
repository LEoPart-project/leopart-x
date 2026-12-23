# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np

import dolfinx
import leopart

mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)
x, p2c = leopart.generation.mesh_fill(mesh, 25)
x = np.c_[x, np.zeros_like(x[:, 0])]
ptcls = leopart.Particles(mesh.comm, x, p2c)

xp = ptcls.x().array

ptcls.add_property("rank", ()).array[:] = mesh.comm.rank
ptcls.add_property("scalar", ()).array[:] = \
    np.sin(np.pi * xp[:, 0]) * np.sin(np.pi * xp[:, 1])
ptcls.add_property("vector", [2]).array[:] = np.sin(xp[:, :2])

fi = leopart.io.XDMFParticlesFile(MPI.COMM_WORLD, "example.xdmf", "w")


def u_f(x):
    return np.stack((x[1] * (1 - x[0] ** 2), -x[0] * (1 - x[1] ** 2)))


V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
u = dolfinx.fem.Function(V)
u.interpolate(u_f)

ptcls.add_property("u", [2])

properties_to_write = ["rank", "scalar", "vector"]
dt = 0.25
t = 0.0
tableau = leopart.advect.tableaus.order2.explicit_midpoint()
tableau.check_and_create_properties(ptcls)
# Bounding-box trees for particles relocation cannot find by walking. The
# mesh does not change, so they are created once.
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
for step in range(25):
    t += dt
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda t: u, t, dt)
    fi.write_particles(ptcls, t, properties_to_write)

fi.close()
