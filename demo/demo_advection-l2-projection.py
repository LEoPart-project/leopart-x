# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Advection of a scalar field carried by particles, and its local
# projection onto a function of the mesh using `leopart.transfer`.
#
# The particles carry a field that is initially set to one in a disc
# and zero elsewhere. They move with a velocity that turns them about
# the centre of the square, and that is reversed half way, so that they
# return to where they started. Along the way the field is projected
# onto a discontinuous space in two ways:
#
# - by the local $l_2$ projection, the function $u$ of the space that
#   minimises, in each cell,
#
#   $$
#     \sum_p (u(x_p) - \phi_p)^2
#   $$
#
#   over the particles $p$ of the cell, at $x_p$ with the value
#   $\phi_p$. It is solved cell by cell, with no global system, and
#   needs at least as many particles in each cell as the space has
#   locally non-zero basis functions;
# - by the same projection with the DoFs of $u$ bounded below by zero
#   and above by one.
#
# The first overshoots the bounds of the field in the cells that the
# edge of the disc cuts, and the second does not.
#
# The demo writes the particles and both projections to file as it
# goes, to open in ParaView.

from mpi4py import MPI

import numpy as np

import dolfinx
import leopart
import ufl


def pprint(*msg):
    if MPI.COMM_WORLD.rank == 0:
        print(*msg, flush=True)


mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)


def u_f(x):
    return np.stack((x[1] * (1 - x[0] ** 2), -x[0] * (1 - x[1] ** 2)))


def phi0_f(x):
    return np.where((x[0] - 0.4) ** 2 + x[1] ** 2 < 0.3 ** 2, 1.0, 0.0)


# The velocity, a function of the mesh. It has no component normal to
# the boundary, so no particle leaves the mesh.
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (mesh.geometry.dim,)))
u = dolfinx.fem.Function(V)
u.interpolate(u_f)
u.x.scatter_forward()

# Particles at random positions, 15 to a cell
xp, p2cell = leopart.generation.mesh_fill(mesh, 15, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(mesh.comm, xp, p2cell)
pprint("Number of particles:",
       mesh.comm.allreduce(xp.shape[0], op=MPI.SUM))

# The field, with a value for each particle, set from the particles'
# positions
ptcls.add_field("phi", [1])
ptcls.field("phi").data()[:, 0] = phi0_f(ptcls.x().data().T)

# The projections of the field
W = dolfinx.fem.functionspace(mesh, ("DG", 1))
phi = dolfinx.fem.Function(W, name="phi")
phi_bounded = dolfinx.fem.Function(W, name="phi_bounded")
phi_start = dolfinx.fem.Function(W)


def project():
    leopart.transfer.transfer_to_function(phi, ptcls, ptcls.field("phi"))
    leopart.transfer.transfer_to_function_constrained(
        phi_bounded, ptcls, ptcls.field("phi"), 0.0, 1.0)
    # The projections set the DoFs of the cells a process owns
    phi.x.scatter_forward()
    phi_bounded.x.scatter_forward()


project()
phi_start.x.array[:] = phi.x.array

# The particles and the projections are written every few steps for
# later visualisation
particles_file = leopart.io.XDMFParticlesFile(
    mesh.comm, "advection-l2-projection_particles.xdmf")
functions_file = dolfinx.io.VTXWriter(
    mesh.comm, "advection-l2-projection_functions.bp", [phi, phi_bounded])
particles_file.write_particles(ptcls, 0.0, ["phi"])
functions_file.write(0.0)

# The time stepping scheme
tableau = leopart.advect.tableaus.order2.explicit_midpoint()
tableau.check_and_create_fields(ptcls)

# Bounding-box trees for particles the relocation algorithm cannot find
# by traversing neighbouring cells.
# The mesh does not change, so they are created once.
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

t_max = 2.0 * np.pi
n_steps = 80
dt = t_max / n_steps
write_interval = 10
t = 0.0
for j in range(n_steps):
    t += dt
    if j == n_steps // 2:
        pprint(f"Reverse the velocity after step {j}")
        u.x.array[:] *= -1
        u.x.scatter_forward()

    # Move the particles. The velocity is given as a function of time.
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: u, t, dt)

    if (j + 1) % write_interval == 0:
        pprint(f"Project and write at step {j + 1}, t = {t:.3f}")
        project()
        particles_file.write_particles(ptcls, t, ["phi"])
        functions_file.write(t)

particles_file.close()
functions_file.close()


# A function of this space takes its largest and smallest values at its
# DoFs, so their range is the range of the function. Adding zero turns
# a rounded -0.0 into 0.0.
def value_range(f):
    return np.round(
        [mesh.comm.allreduce(f.x.array.min(), op=MPI.MIN),
         mesh.comm.allreduce(f.x.array.max(), op=MPI.MAX)], 3) + 0.0


# The particles are back where they started, up to the error of the
# time stepping, and so is the projection
l2_difference = mesh.comm.allreduce(
    dolfinx.fem.assemble_scalar(
        dolfinx.fem.form((phi - phi_start) ** 2 * ufl.dx)),
    op=MPI.SUM) ** 0.5

pprint("Range of the projections at the final time")
pprint("  local l2 projection:   [{:.3f}, {:.3f}]".format(*value_range(phi)))
pprint("  bounded l2 projection: [{:.3f}, {:.3f}]".format(
    *value_range(phi_bounded)))
pprint(f"L2 norm of the change of the local l2 projection from the start "
       f"to the final time: {l2_difference:.3e}")
