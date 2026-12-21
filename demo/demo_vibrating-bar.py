# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# An elastic bar, held at both ends, vibrates along its length, by the
# material point method.
#
# The bar has length $L$, density $\rho$ and stiffness $E$ at rest. A
# point of it that rests at $X$ is at $x(X, t)$ and moves with velocity
# $v$, the stretch of the bar there is $F = \partial x / \partial X$
# and
#
# $$
#   \rho \frac{\partial v}{\partial t} = \frac{\partial P}{\partial X},
#   \qquad P = E (F - 1).
# $$
#
# Starting unstretched with the velocity $v_0 \sin(\pi X / L)$, the
# bar vibrates with the frequency $\omega = (\pi / L) (E / \rho)^{1/2}$,
# and its mean velocity is
#
# $$
#   \bar{v}(t) = \frac{2 v_0}{\pi} \cos(\omega t).
# $$
#
# The particles are the bar: each is a piece of it, of length $V_p$ at
# rest, that carries its velocity $v_p$ and its stretch $F_p$ as it
# moves. The mesh holds nothing from one time step to the next. In each
# step the velocity $v_h$ of the mesh is such that
#
# $$
#   \sum_p V_p \, \rho \, v_h(x_p) \, w(x_p) =
#   \sum_p V_p \left( \rho \, v_p \, w(x_p) - \Delta t \, P(F_p) F_p
#     \frac{\partial w}{\partial x}(x_p) \right)
# $$
#
# for all test functions $w$, the equation of motion multiplied by $w$
# and integrated by parts over the bar at rest, where the integral is a
# sum over the particles. The particles then take their velocities from
# $v_h$, stretch by its gradient and move with it.

from mpi4py import MPI
from petsc4py import PETSc

import matplotlib.pyplot as plt
import numpy as np

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl
from leopart.forms import ParticleCoefficient, expression, form


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


# The amplitude $v_0$ is small enough that no particle leaves its cell.
# The gradient of $w$ is discontinuous from cell to cell, and the sum
# of the force is in error where particles have crossed: with
# $v_0 = 0.03$ the error of the mean velocity is 15% of its amplitude,
# where here it is 1%.
length, rho, E, v0 = 1.0, 1.0, 1.0, 0.01
omega = np.pi / length * (E / rho) ** 0.5

n = 32
mesh = dolfinx.mesh.create_interval(MPI.COMM_WORLD, n, [0.0, length])

# Particles at the two Gauss points of each cell. Each is half of a cell.
gauss_points = dolfinx.fem.functionspace(mesh, basix.ufl.element(
    "Lagrange", mesh.basix_cell(), 1, discontinuous=True,
    lagrange_variant=basix.LagrangeVariant.gl_warped))
xp, p2cell = leopart.generation.generate_at_dof_coords(gauss_points)
ptcls = leopart.Particles(mesh.comm, xp, p2cell)
volume = length / (2 * n)

# The bar starts unstretched
ptcls.add_field("v", [1])
ptcls.add_field("F", [1])
ptcls.field("v").data()[:, 0] = v0 * np.sin(
    np.pi * ptcls.x().data()[:, 0] / length)
ptcls.field("F").data()[:] = 1.0

# Two periods, in time steps of a fifth of the time that a wave of speed
# $(E / \rho)^{1/2}$ takes to cross a cell
t_max = 2 * 2 * np.pi / omega
n_steps = round(t_max / (0.2 * length / n / (E / rho) ** 0.5))
dt = t_max / n_steps

dp = leopart.forms.particle_measure(mesh, ptcls)
v_p = ParticleCoefficient(mesh, ptcls, "v")
F_p = ParticleCoefficient(mesh, ptcls, "F")
x = ufl.SpatialCoordinate(mesh)

# The velocity of the mesh, which is zero at the ends of the bar
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
v_h = dolfinx.fem.Function(V)
mesh.topology.create_connectivity(0, 1)
bc = dolfinx.fem.dirichletbc(0.0, dolfinx.fem.locate_dofs_topological(
    V, 0, dolfinx.mesh.exterior_facet_indices(mesh.topology)), V)

# The sums over the particles of the momentum and the force
P = E * (F_p - 1)
a = form(volume * rho * u * w * dp)
L = form(volume * (rho * v_p * w - dt * P * F_p * w.dx(0)) * dp)

# The updates of the particles from the mesh. Positions have three
# components, whatever the dimension of the mesh.
new_v = expression(v_h, ptcls)
new_F = expression(F_p + dt * v_h.dx(0) * F_p, ptcls)
new_x = expression(ufl.as_vector([x[0] + dt * v_h, 0.0, 0.0]), ptcls)

# The mean velocity of the bar
mean_v = form(volume / length * v_p * dp)

A = leopart.forms.create_matrix_petsc(a)
b = dolfinx.fem.petsc.create_vector(V)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")

tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
t = dt * np.arange(n_steps + 1)
mean_v_t = np.zeros_like(t)
mean_v_t[0] = mesh.comm.allreduce(
    leopart.forms.assemble_scalar(mean_v), op=MPI.SUM)
for j in range(1, n_steps + 1):
    # The matrix and the right-hand side are sums over the particles
    # where they are now
    A.zeroEntries()
    leopart.forms.assemble_matrix(A, a, [bc])
    A.assemble()
    with b.localForm() as b_local:
        b_local.set(0)
    leopart.forms.assemble_vector(b, L)
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    dolfinx.fem.petsc.set_bc(b, [bc])
    ksp.solve(b, v_h.x.petsc_vec)
    v_h.x.scatter_forward()

    # The particles take their velocities from the mesh, stretch and
    # move
    ptcls.field("v").interpolate(new_v)
    ptcls.field("F").interpolate(new_F)
    ptcls.x().interpolate(new_x)
    ptcls.relocate(mesh, tree, global_tree)

    mean_v_t[j] = mesh.comm.allreduce(
        leopart.forms.assemble_scalar(mean_v), op=MPI.SUM)

for obj in (ksp, b, A):
    obj.destroy()

exact = 2 * v0 / np.pi * np.cos(omega * t)
pprint("Largest error of the mean velocity, over its amplitude: "
       f"{np.abs(mean_v_t - exact).max() / (2 * v0 / np.pi):.2%}", rank=0)

if mesh.comm.rank == 0:
    plt.plot(t, exact, "k-", label="Exact")
    plt.plot(t[::20], mean_v_t[::20], "o", mfc="none",
             label="Material points")
    plt.xlabel("$t$")
    plt.ylabel(r"$\bar{v}$")
    plt.legend()
    plt.show()
