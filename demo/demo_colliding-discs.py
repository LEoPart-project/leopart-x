# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Two elastic discs collide off-centre, deform, turn and rebound, by the
# material point method.
#
# The particles are the solid: each carries its velocity $v_p$ and its
# deformation gradient $F_p$ as it moves from cell to cell. The mesh
# fills the box that the discs move in, and holds nothing from one time
# step to the next. The integrals over the solid are sums over the
# particles, such as the internal force
#
# $$
#   f(v) = -\sum_p V_p \, \tau(F_p) : \nabla v(x_p),
#   \qquad \tau = \frac{\partial \psi}{\partial F} F^T,
# $$
#
# where $V_p$ is the particle's initial volume and $\psi$ the energy
# density of a neo-Hookean solid. DOLFINx's forms alone do not do this:
# their quadrature points, and the data at them, are fixed to the cells.
#
# There is no contact algorithm. The discs interact because they move in
# one velocity field, which is continuous over the mesh.

from mpi4py import MPI

import matplotlib.pyplot as plt
import numpy as np

import basix.ufl
import dolfinx
import leopart
import ufl
from leopart.forms import ParticleCoefficient, expression, form


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


n = 80
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, n, n, cell_type=dolfinx.mesh.CellType.quadrilateral)

# Particles at the 2 x 2 Gauss points of each cell, where they are in
# either disc. Each stands for a quarter of a cell.
gauss_points = dolfinx.fem.functionspace(mesh, basix.ufl.element(
    "Lagrange", mesh.basix_cell(), 1, discontinuous=True,
    lagrange_variant=basix.LagrangeVariant.gl_warped))
xp, p2cell = leopart.generation.generate_at_dof_coords(gauss_points)
radius = 0.18
in_left = np.linalg.norm(xp - [0.28, 0.44, 0.0], axis=1) < radius
in_right = np.linalg.norm(xp - [0.72, 0.56, 0.0], axis=1) < radius
in_disc = in_left | in_right
ptcls = leopart.Particles(mesh.comm, xp[in_disc], p2cell[in_disc])
pprint(f"num particles: {np.count_nonzero(in_disc)}")
volume = 1.0 / (4 * n**2)

# The discs move towards each other, undeformed
v_property = ptcls.add_property("v", [2])
F_property = ptcls.add_property("F", [2, 2])
stress_property = ptcls.add_property("stress", ())
v_property.array[:, 0] = np.where(in_left[in_disc], 0.25, -0.25)
F_property.array[:] = np.eye(2)

# The density and elastic parameters. The time step is a fifth of the
# time that a wave of speed $(E / \rho)^{1/2}$ takes to cross a cell.
rho, E, nu = 1000.0, 1000.0, 0.3
mu, lmbda = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
t_max = 1.2
dt = 0.2 / n / (E / rho) ** 0.5
n_steps = round(t_max / dt)

dp = leopart.forms.particle_measure(mesh, ptcls)
v_p = ParticleCoefficient(mesh, ptcls, "v")
F_p = ParticleCoefficient(mesh, ptcls, "F")
x = ufl.SpatialCoordinate(mesh)

# UFL differentiates the energy density at each particle
F = ufl.variable(F_p)
J = ufl.det(F)
psi = (mu / 2 * (ufl.tr(F.T * F) - 2 - 2 * ufl.ln(J))
       + lmbda / 2 * ufl.ln(J) ** 2)
tau = ufl.diff(psi, F) * F_p.T

# The velocity and acceleration on the mesh, and the sums over particles
# that give them: the momentum and the force, over the lumped mass
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
v = ufl.TestFunction(V)
v_h, a_h = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
m_h = dolfinx.fem.Function(V)
mass = form(rho * volume * (v[0] + v[1]) * dp)
momentum = form(rho * volume * ufl.inner(v_p, v) * dp)
force = form(-volume * ufl.inner(tau, ufl.grad(v)) * dp)

# The updates of the particles from the mesh. Positions have three
# components, whatever the dimension of the mesh.
step = dolfinx.fem.Constant(mesh, dt)
new_v = expression(v_p + step * a_h, ptcls)
new_F = expression(F_p + step * ufl.grad(v_h) * F_p, ptcls)
new_x = expression(ufl.as_vector(
    [x[0] + step * v_h[0], x[1] + step * v_h[1], 0.0]), ptcls)

# The norm of the deviatoric part of the Cauchy stress in the plane, to
# plot
s = ufl.dev(tau / J)
shear_stress = expression(ufl.sqrt(ufl.inner(s, s)), ptcls)

# The energies and momenta of the discs, which the collision conserves
kinetic = form(rho * volume / 2 * ufl.inner(v_p, v_p) * dp)
elastic = form(volume * psi * dp)
momentum_x = form(rho * volume * v_p[0] * dp)
angular = form(rho * volume * (x[0] * v_p[1] - x[1] * v_p[0]) * dp)


def assemble(f, L):
    f.x.array[:] = 0.0
    leopart.forms.assemble_vector(f.x.array, L)
    f.x.scatter_reverse(dolfinx.la.InsertMode.add)
    f.x.scatter_forward()


def total(M):
    return mesh.comm.allreduce(leopart.forms.assemble_scalar(M), op=MPI.SUM)


def snapshot(t):
    stress_property.interpolate(shear_stress)
    data = mesh.comm.gather(np.c_[
        ptcls.x.array[:, :2], stress_property.array])
    if mesh.comm.rank == 0:
        snapshots.append((t, np.vstack(data)))


tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
snapshots = []
snapshot(0.0)
history = [[total(M) for M in (kinetic, elastic, momentum_x, angular)]]
for j in range(1, n_steps + 1):
    # The acceleration on the mesh, where there are particles
    assemble(m_h, mass)
    m_h.x.array[m_h.x.array <= 0.0] = 1.0
    assemble(a_h, force)
    a_h.x.array[:] /= m_h.x.array

    # The particles keep their velocities and add the mesh's change of
    # them. The mesh's velocity comes from the new ones: updating $F_p$
    # with that of the old ones, before the force, adds energy.
    v_property.interpolate(new_v)
    assemble(v_h, momentum)
    v_h.x.array[:] /= m_h.x.array
    F_property.interpolate(new_F)
    ptcls.x.interpolate(new_x)
    ptcls.relocate(mesh, tree, global_tree)

    if j % (n_steps // 40) == 0:
        history.append(
            [total(M) for M in (kinetic, elastic, momentum_x, angular)])
    if j % (n_steps // 3) == 0:
        pprint(f"Time step {j}, t = {j * dt:.2f}", rank=0)
        snapshot(j * dt)

kinetic_t, elastic_t, momentum_t, angular_t = np.array(history).T
energy_t = kinetic_t + elastic_t
pprint("Kinetic energy, first, least and last: "
       f"{kinetic_t[0]:.3f}, {kinetic_t.min():.3f}, {kinetic_t[-1]:.3f}",
       rank=0)
pprint("Largest change of the total energy:    "
       f"{np.abs(energy_t / energy_t[0] - 1).max():.2%}", rank=0)
pprint("Largest change of angular momentum:    "
       f"{np.abs(angular_t / angular_t[0] - 1).max():.2%}", rank=0)
pprint("Largest total momentum in x:           "
       f"{np.abs(momentum_t).max():.3e}", rank=0)

# Plot the particles coloured by the deviatoric stress. It is noisy after
# the impact, the gradients of the mesh's functions being discontinuous
# where particles cross from cell to cell.
if mesh.comm.rank == 0:
    fig, axes = plt.subplots(
        1, len(snapshots), figsize=(14, 4), layout="constrained")
    vmax = max(np.percentile(data[:, 2], 99) for _, data in snapshots)
    for ax, (t, data) in zip(axes, snapshots, strict=True):
        points = ax.scatter(*data[:, :2].T, c=data[:, 2], s=1,
                            vmin=0.0, vmax=vmax)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
               title=f"t = {t:.2f}")
    fig.colorbar(points, ax=axes, label="Deviatoric stress")
    plt.show()
