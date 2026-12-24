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
# rest, that carries its position $x_p$, its velocity $v_p$ and its
# stretch $F_p$. The mesh holds nothing of its own. Where the particles
# are now, the velocity $v_h$ and the acceleration $a_h$ of the mesh are
# such that
#
# $$
#   \sum_p V_p \, \rho \, v_h(x_p) \, w(x_p) =
#   \sum_p V_p \, \rho \, v_p \, w(x_p), \qquad
#   \sum_p V_p \, \rho \, a_h(x_p) \, w(x_p) =
#     - \int_0^L \sigma_h \frac{\partial w}{\partial x} \, \mathrm{d}x
# $$
#
# for all test functions $w$. The first is the projection of the
# particles' velocities. The second is the equation of motion multiplied
# by $w$ and integrated by parts, in which $\sigma_h$ is the $l_2$
# projection of the particles' stresses $P(F_p)$ onto each cell, and
# the force an integral of it over the mesh. The particles move with
# the mesh, accelerate with it and stretch by its gradient,
#
# $$
#   \frac{\mathrm{d} x_p}{\mathrm{d} t} = v_h(x_p), \qquad
#   \frac{\mathrm{d} v_p}{\mathrm{d} t} = a_h(x_p), \qquad
#   \frac{\mathrm{d} F_p}{\mathrm{d} t} =
#     F_p \frac{\partial v_h}{\partial x}(x_p),
# $$
#
# which the fourth order Runge-Kutta method integrates in time.
#
# The force is not a sum over the particles, as
#
# $$
#   \sum_p V_p \, P(F_p) F_p \frac{\partial w}{\partial x}(x_p),
# $$
#
# because the gradient of $w$ is discontinuous from cell to cell. Each
# particle's piece of the bar then counts wholly in the cell of the
# particle, also where it lies across two cells, and the error of the
# sum grows as the mesh is refined. Nor is the method in time of first
# order: with particles crossing from cell to cell, its error feeds
# energy to the bar, which in the end tears it apart.

from mpi4py import MPI
from petsc4py import PETSc

import matplotlib.pyplot as plt
import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl
from leopart.forms import ParticleCoefficient, expression, form


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


# With the amplitude $v_0$ the bar stretches by up to 10%, and its
# particles cross from cell to cell
length, rho, E, v0 = 1.0, 1.0, 1.0, 0.1
omega = np.pi / length * (E / rho) ** 0.5

n = 32
mesh = dolfinx.mesh.create_interval(MPI.COMM_WORLD, n, [0.0, length])

# Eight particles in each cell, each at the middle of an eighth of it
np_per_cell = 8
num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
ends = mesh.geometry.x[mesh.geometry.dofmaps[0][:num_cells], 0]
s = (np.arange(np_per_cell) + 0.5) / np_per_cell
xp = np.zeros((num_cells * np_per_cell, 3))
xp[:, 0] = (ends[:, :1] + s * (ends[:, 1:] - ends[:, :1])).ravel()
p2cell = np.repeat(np.arange(num_cells, dtype=np.int32), np_per_cell)
ptcls = leopart.Particles(mesh.comm, xp, p2cell)
volume = length / (np_per_cell * n)

# The bar starts unstretched
v_property = ptcls.add_property("v", ())
F_property = ptcls.add_property("F", ())
P_property = ptcls.add_property("P", ())
v_property.array[:] = v0 * np.sin(np.pi * ptcls.x.array[:, 0] / length)
F_property.array[:] = 1.0

# The Runge-Kutta method, by its Butcher tableau
tableau = leopart.advect.tableaus.order4.classic()
num_stages = len(tableau.b)

# For each of the position, the velocity and the stretch: its values
# now, and properties for its values at the start of a time step and
# its rate of change at each stage
state = [(values, ptcls.add_property(f"{name}_start", ()),
          [ptcls.add_property(f"{name}_rate_{i}", ())
           for i in range(num_stages)])
         for name, values in (("x", lambda: ptcls.x.array[:, 0]),
                              ("v", lambda: v_property.array),
                              ("F", lambda: F_property.array))]

# Two periods, in time steps of a fifth of the time that a wave of speed
# $(E / \rho)^{1/2}$ takes to cross a cell
t_max = 2 * 2 * np.pi / omega
n_steps = round(t_max / (0.2 * length / n / (E / rho) ** 0.5))
dt = t_max / n_steps

dp = leopart.forms.particle_measure(mesh, ptcls)
v_p = ParticleCoefficient(mesh, ptcls, "v")
F_p = ParticleCoefficient(mesh, ptcls, "F")
x = ufl.SpatialCoordinate(mesh)

# The velocity and the acceleration of the mesh, which are zero at the
# ends of the bar
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
v_h, a_h = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
mesh.topology.create_connectivity(0, 1)
bc = dolfinx.fem.dirichletbc(0.0, dolfinx.fem.locate_dofs_topological(
    V, 0, dolfinx.mesh.exterior_facet_indices(mesh.topology)), V)

# The stress of the particles and its projection onto each cell
new_P = expression(E * (F_p - 1), ptcls)
sigma_h = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 1)))

# The sums over the particles of the mass and the momentum, and the
# integral over the mesh of the force
a = form(volume * rho * u * w * dp)
L_v = form(volume * rho * v_p * w * dp)
L_a = dolfinx.fem.form(-sigma_h * w.dx(0) * ufl.dx)

# The rates of change of the particles' positions, velocities and
# stretches
rates = [expression(v_h, ptcls), expression(a_h, ptcls),
         expression(F_p * v_h.dx(0), ptcls)]

# The mean velocity of the bar
mean_v = form(volume / length * v_p * dp)

A = leopart.forms.create_matrix_petsc(a)
b = dolfinx.fem.petsc.create_vector(V)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")


def compute_rates(stage):
    # The matrix and the momentum are sums over the particles where
    # they are now, and the force is that of their stresses now
    A.zeroEntries()
    leopart.forms.assemble_matrix(A, a, [bc])
    A.assemble()
    P_property.interpolate(new_P)
    leopart.transfer.transfer_to_function(sigma_h, ptcls, P_property)
    for f_h, L, assemble_vector in (
            (v_h, L_v, leopart.forms.assemble_vector),
            (a_h, L_a, dolfinx.fem.petsc.assemble_vector)):
        with b.localForm() as b_local:
            b_local.set(0)
        assemble_vector(b, L)
        b.ghostUpdate(
            addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        dolfinx.fem.petsc.set_bc(b, [bc])
        ksp.solve(b, f_h.x.petsc_vec)
        f_h.x.scatter_forward()
    for (_, _, stage_rates), new_rate in zip(state, rates):
        stage_rates[stage].interpolate(new_rate)


tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
t = dt * np.arange(n_steps + 1)
mean_v_t = np.zeros_like(t)
mean_v_t[0] = mesh.comm.allreduce(
    leopart.forms.assemble_scalar(mean_v), op=MPI.SUM)
for j in range(1, n_steps + 1):
    for values, start, _ in state:
        start.array[:] = values()

    # The particles carry their properties from cell to cell and from
    # process to process as they move from stage to stage
    for i in range(num_stages):
        if i > 0:
            for values, start, stage_rates in state:
                values()[:] = start.array + dt * sum(
                    tableau.a[i, k] * stage_rates[k].array for k in range(i))
            ptcls.relocate(mesh, tree, global_tree)
        compute_rates(i)
    for values, start, stage_rates in state:
        values()[:] = start.array + dt * sum(
            b_k * rate.array for b_k, rate in zip(tableau.b, stage_rates))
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
