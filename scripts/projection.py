# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# A field carried by particles and its bounded local projection onto a
# function of the mesh, as the particles turn about the centre of the
# square and back. Also a slice of the local projection with and
# without bounds, at the initial time.
#
# Run in serial:
#   python3 projection.py

from mpi4py import MPI

import common
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

import dolfinx
import leopart

mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)


def phi0_f(x):
    disc = (x[0] - 0.4) ** 2 + x[1] ** 2 < 0.35 ** 2
    slot = (np.abs(x[1]) < 0.07) & (x[0] > 0.3)
    return np.where(disc & ~slot, 1.0, 0.0)


V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
u = dolfinx.fem.Function(V)
u.interpolate(common.u_f)

xp, p2cell = leopart.generation.mesh_fill(mesh, 15, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(mesh.comm, xp, p2cell)
phi_p = ptcls.add_field("phi", ())
phi_p.interpolate(phi0_f)

W = dolfinx.fem.functionspace(mesh, ("DG", 1))
phi = dolfinx.fem.Function(W)
phi_bounded = dolfinx.fem.Function(W)


def project():
    leopart.transfer.transfer_to_function(phi, ptcls, phi_p)
    leopart.transfer.transfer_to_function_constrained(
        phi_bounded, ptcls, phi_p, 0.0, 1.0)


project()

# The slice: both projections along a line through the disc
x_line = np.linspace(-0.2, 1.0, 1201)
points = np.c_[x_line, np.full_like(x_line, 0.2011), np.zeros_like(x_line)]
bb_tree = dolfinx.geometry.bb_tree(mesh, 2)
colliding = dolfinx.geometry.compute_colliding_cells(
    mesh, dolfinx.geometry.compute_collisions_points(bb_tree, points), points)
cells = colliding.array[colliding.offsets[:-1]]

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
ax.axhline(0.0, color=common.grid, lw=1)
ax.axhline(1.0, color=common.grid, lw=1)
ax.plot(x_line, phi.eval(points, cells), color=common.colours[1], lw=1.6,
        label="least squares")
ax.plot(x_line, phi_bounded.eval(points, cells), color=common.colours[0],
        lw=1.6, label="bounded")
ax.set_xlim(x_line[0], x_line[-1])
ax.set_yticks([0.0, 1.0])
ax.set_xticks([])
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9))
fig.tight_layout()
fig.savefig(common.out_dir / "bounded.png")
plt.close(fig)

# The animation: particles on the left, bounded projection on the right
tableau = leopart.advect.tableaus.order4.classic()
tableau.check_and_create_fields(ptcls)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "field", ["#34466a", common.colours[1]])
fig, axs = common.panels(2, size=3.2)
dots = axs[0].scatter(*ptcls.x().array[:, :2].T, c=phi_p.array, s=1.0,
                      linewidths=0, cmap=cmap, vmin=0.0, vmax=1.0)
triangulation = common.dg1_triangulation(W)
surface = axs[1].tripcolor(triangulation, phi_bounded.x.array,
                           shading="gouraud", cmap=cmap, vmin=0.0, vmax=1.0)
cell_x = mesh.geometry.x[mesh.geometry.dofmaps[0], :2]
for ax in axs:
    common.draw_mesh(ax, cell_x)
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
    project()
    dots.set_offsets(ptcls.x().array[:, :2])
    dots.set_array(phi_p.array)
    surface.set_array(phi_bounded.x.array)
    frames.append(common.frame(fig))

common.save_gif("projection.gif", frames, colours=32)
