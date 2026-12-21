# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Particles coloured by the process that owned them at the start, as
# they turn about the centre of the square and back, crossing from the
# cells of one process to those of another. The cells of each process
# are shaded behind them, and the mesh and its partition drawn over them.
#
# Run on four processes:
#   mpirun -n 4 python3 parallel.py

from mpi4py import MPI

import common
import matplotlib.colors
import numpy as np

import dolfinx
import leopart

comm = MPI.COMM_WORLD
mesh = dolfinx.mesh.create_rectangle(
    comm, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)

V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
u = dolfinx.fem.Function(V)
u.interpolate(common.u_f)
u.x.scatter_forward()

xp, p2cell = leopart.generation.mesh_fill(mesh, 6, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(comm, xp, p2cell)
ptcls.add_field("origin", ()).array[:] = comm.rank

tableau = leopart.advect.tableaus.order4.classic()
tableau.check_and_create_fields(ptcls)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)


def gather(a):
    a = comm.gather(np.array(a))
    return np.concatenate(a) if comm.rank == 0 else None


# The vertices of the cells each process owns
n_cells = mesh.topology.index_map(2).size_local
cell_x = gather(mesh.geometry.x[mesh.geometry.dofmaps[0][:n_cells], :2])
cell_rank = gather(np.full(n_cells, comm.rank))

cmap = matplotlib.colors.ListedColormap(common.colours[:comm.size])
if comm.rank == 0:
    fig, (ax,) = common.panels(1, size=3.8)
    ax.tripcolor(cell_x[:, :, 0].ravel(), cell_x[:, :, 1].ravel(),
                 np.arange(3 * len(cell_x)).reshape(-1, 3),
                 facecolors=cell_rank, cmap=cmap, vmin=-0.5,
                 vmax=comm.size - 0.5, alpha=0.22, linewidth=0)
    common.draw_mesh(ax, cell_x, cell_rank)
    dots = ax.scatter([], [], c=[], s=3.2, linewidths=0, cmap=cmap,
                      vmin=-0.5, vmax=comm.size - 0.5)
    frames = []


def draw():
    x = gather(ptcls.x().array[:, :2])
    origin = gather(ptcls.field("origin").array)
    if comm.rank == 0:
        dots.set_offsets(x)
        dots.set_array(origin)
        frames.append(common.frame(fig))


draw()
n_steps = 60
dt = 2.0 * np.pi / n_steps
t = 0.0
for j in range(n_steps):
    t += dt
    if j == n_steps // 2:
        u.x.array[:] *= -1
        u.x.scatter_forward()
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: u, t, dt)
    draw()

if comm.rank == 0:
    common.save_gif("parallel.gif", frames, colours=64)
