# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# An image carried by particles, one to a pixel, in a velocity that
# turns them about the centre of the square and is reversed half way.
#
# Run in serial, with the path of the image as the argument:
#   python3 hero.py leopard.jpg

import sys

from mpi4py import MPI

import common
import imageio
import numpy as np

import dolfinx
import leopart

mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)

V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
u = dolfinx.fem.Function(V)
u.interpolate(common.u_f)

# "Leopard" by Mark Kent (flamesworddragon) is licensed under CC BY-SA 2.0.
data = imageio.v2.imread(sys.argv[1])
n_rows, n_cols = data.shape[:2]
r, c = np.indices((n_rows, n_cols))
xp = np.c_[-1.0 + (c.ravel() + 0.5) * 2.0 / n_cols,
           1.0 - (r.ravel() + 0.5) * 2.0 / n_rows,
           np.zeros(r.size)]

ptcls = leopart.Particles(mesh.comm, xp, np.zeros(xp.shape[0], dtype=np.int32))
ptcls.add_field("rgb", [3]).array[:] = data.reshape((-1, 3)) / 255.0

tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
ptcls.relocate_bbox(mesh, tree, global_tree,
                    np.arange(xp.shape[0], dtype=np.int32))
ptcls.drop_search_neighbourhood()

tableau = leopart.advect.tableaus.order4.classic()
tableau.check_and_create_fields(ptcls)

fig, (ax,) = common.panels(1, size=3.8)
points = ax.scatter(*ptcls.x().array[:, :2].T, c=ptcls.field("rgb").array,
                    s=3.5, marker="s", linewidths=0)
frames = [common.frame(fig)]

n_steps = 60
dt = 2.0 * np.pi / n_steps
t = 0.0
for j in range(n_steps):
    t += dt
    if j == n_steps // 2:
        u.x.array[:] *= -1
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: u, t, dt)
    points.set_offsets(ptcls.x().array[:, :2])
    points.set_facecolors(ptcls.field("rgb").array)
    frames.append(common.frame(fig))

common.save_gif("hero.gif", frames, colours=96)
