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
# stretch $F_p$. The mesh holds nothing of its own. At each stage of
# each time step
#
# 1. the mesh takes its velocity $v_h$ and its acceleration $a_h$ from
#    the particles, where they are now,
# 2. the particles take their rates of change from the mesh, and
# 3. the particles move, and carry what they hold with them.

from mpi4py import MPI
from petsc4py import PETSc

import matplotlib.pyplot as plt
import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl
from leopart.forms import ParticleCoefficient, expression, form

# With the amplitude $v_0$ the bar stretches by up to 10%, and its
# particles cross from cell to cell
length, rho, E, v0 = 1.0, 1.0, 1.0, 0.1
wave_speed = (E / rho) ** 0.5
omega = np.pi / length * wave_speed

n = 32
h = length / n
mesh = dolfinx.mesh.create_interval(MPI.COMM_WORLD, n, [0.0, length])

# Eight particles in each cell, each at the middle of an eighth of it.
# A row of `cell_ends` holds the two ends of a cell, and `fractions`
# how far along a cell each of its particles is
np_per_cell = 8
num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
cell_ends = mesh.geometry.x[mesh.geometry.dofmaps[0][:num_cells], 0]
left, right = cell_ends[:, :1], cell_ends[:, 1:]
fractions = (np.arange(np_per_cell) + 0.5) / np_per_cell
xp = np.zeros((num_cells * np_per_cell, 3))
xp[:, 0] = (left + fractions * (right - left)).ravel()
p2cell = np.repeat(np.arange(num_cells, dtype=np.int32), np_per_cell)
ptcls = leopart.Particles(mesh.comm, xp, p2cell)

# The length $V_p$ at rest of each particle's piece of the bar
particle_length = h / np_per_cell

# The velocity, the stretch and the stress of each particle. The bar
# starts unstretched
v_property = ptcls.add_property("v", ())
F_property = ptcls.add_property("F", ())
P_property = ptcls.add_property("P", ())
v_property.array[:] = v0 * np.sin(np.pi * ptcls.x.array[:, 0] / length)
F_property.array[:] = 1.0

# The particles' properties as coefficients of forms, and the measure
# of a sum over the particles
dp = leopart.forms.particle_measure(mesh, ptcls)
v_p = ParticleCoefficient(mesh, ptcls, "v")
F_p = ParticleCoefficient(mesh, ptcls, "F")

# ## From the particles to the mesh
#
# The velocity $v_h$ and the acceleration $a_h$ of the mesh are
# continuous and linear in each cell, and zero at the ends of the bar
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
v_h, a_h = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
mesh.topology.create_connectivity(0, 1)
bc = dolfinx.fem.dirichletbc(0.0, dolfinx.fem.locate_dofs_topological(
    V, 0, dolfinx.mesh.exterior_facet_indices(mesh.topology)), V)

# The velocity of the mesh is the projection of the particles'
# velocities,
#
# $$
#   \sum_p V_p \, \rho \, v_h(x_p) \, w(x_p) =
#   \sum_p V_p \, \rho \, v_p \, w(x_p)
# $$
#
# for all test functions $w$. On the left is the mass of the particles
# and on the right their momentum
mass = form(particle_length * rho * u * w * dp)
momentum = form(particle_length * rho * v_p * w * dp)

# The acceleration of the mesh is that of the equation of motion,
# multiplied by $w$ and integrated by parts,
#
# $$
#   \sum_p V_p \, \rho \, a_h(x_p) \, w(x_p) =
#     - \int_0^L \sigma_h \frac{\partial w}{\partial x} \, \mathrm{d}x.
# $$
#
# On the left is the same mass and on the right the force. In it,
# $\sigma_h$ is the $l_2$ projection onto each cell of the particles'
# stresses $P(F_p)$. In one dimension the stress $P$, a force on the
# bar at rest, is also the stress on the bar as it is now
new_P = expression(E * (F_p - 1), ptcls)
sigma_h = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 1)))
force = dolfinx.fem.form(-sigma_h * w.dx(0) * ufl.dx)

# The force is not a sum over the particles, as
#
# $$
#   \sum_p V_p \, P(F_p) F_p \frac{\partial w}{\partial x}(x_p),
# $$
#
# because the gradient of $w$ is discontinuous from cell to cell. Each
# particle's piece of the bar then counts wholly in the cell of the
# particle, also where it lies across two cells, and the error of the
# sum grows as the mesh is refined.

A = leopart.forms.create_matrix_petsc(mass)
b = dolfinx.fem.petsc.create_vector(V)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")


def solve(f_h, assemble_vector, rhs):
    # Solve for a function of the mesh, with the mass of the particles
    # as the matrix
    with b.localForm() as b_local:
        b_local.set(0)
    assemble_vector(b, rhs)
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    dolfinx.fem.petsc.set_bc(b, [bc])
    ksp.solve(b, f_h.x.petsc_vec)
    f_h.x.scatter_forward()


# ## From the mesh to the particles
#
# The particles move with the mesh, accelerate with it and stretch by
# its gradient,
#
# $$
#   \frac{\mathrm{d} x_p}{\mathrm{d} t} = v_h(x_p), \qquad
#   \frac{\mathrm{d} v_p}{\mathrm{d} t} = a_h(x_p), \qquad
#   \frac{\mathrm{d} F_p}{\mathrm{d} t} =
#     F_p \frac{\partial v_h}{\partial x}(x_p).
# $$
rates = {"x": expression(v_h, ptcls),
         "v": expression(a_h, ptcls),
         "F": expression(F_p * v_h.dx(0), ptcls)}


def values(name):
    # The position, the velocity or the stretch of the particles now
    if name == "x":
        return ptcls.x.array[:, 0]
    return ptcls.property(name).array


# ## In time
#
# The fourth order Runge-Kutta method, by its Butcher tableau,
# integrates the particles' positions, velocities and stretches. A
# method of first order does not serve: with particles crossing from
# cell to cell, its error feeds energy to the bar, which in the end
# tears it apart.
tableau = leopart.advect.tableaus.order4.classic()
num_stages = len(tableau.b)

# For each of the position, the velocity and the stretch, the particles
# hold its value at the start of a time step and its rate of change at
# each stage
start = {name: ptcls.add_property(f"{name}_start", ()) for name in rates}
stage_rates = {name: [ptcls.add_property(f"{name}_rate_{i}", ())
                      for i in range(num_stages)] for name in rates}

# Two periods, in time steps of a fifth of the time that a wave takes
# to cross a cell
t_max = 2 * 2 * np.pi / omega
n_steps = round(t_max / (0.2 * h / wave_speed))
dt = t_max / n_steps

tree, global_tree = leopart.relocate.create_relocation_trees(mesh)


def compute_rates(stage):
    # The mass is a sum over the particles where they are now
    A.zeroEntries()
    leopart.forms.assemble_matrix(A, mass, [bc])
    A.assemble()

    # The velocity of the mesh, from the momentum of the particles
    solve(v_h, leopart.forms.assemble_vector, momentum)

    # The acceleration of the mesh, from the stresses of the particles
    P_property.interpolate(new_P)
    leopart.transfer.transfer_to_function(sigma_h, ptcls, P_property)
    solve(a_h, dolfinx.fem.petsc.assemble_vector, force)

    # The rates of change of the particles, from the mesh
    for name, rate in rates.items():
        stage_rates[name][stage].interpolate(rate)


def set_state(weights):
    # Each of the position, the velocity and the stretch is its value
    # at the start of the time step and the time step times a weighted
    # sum of its rates of change at the stages. The particles then
    # carry their properties from cell to cell and from process to
    # process
    for name in rates:
        values(name)[:] = start[name].array + dt * sum(
            weight * rate.array
            for weight, rate in zip(weights, stage_rates[name]))
    ptcls.relocate(mesh, tree, global_tree)


# The mean velocity of the bar
mean_v = form(particle_length / length * v_p * dp)

t = dt * np.arange(n_steps + 1)
mean_v_t = np.zeros_like(t)
mean_v_t[0] = mesh.comm.allreduce(
    leopart.forms.assemble_scalar(mean_v), op=MPI.SUM)
for j in range(1, n_steps + 1):
    for name in rates:
        start[name].array[:] = values(name)

    # Each stage starts from the rates of change of the stages before
    # it, and the time step ends with those of all of them
    for i in range(num_stages):
        set_state(tableau.a[i, :i])
        compute_rates(i)
    set_state(tableau.b)

    mean_v_t[j] = mesh.comm.allreduce(
        leopart.forms.assemble_scalar(mean_v), op=MPI.SUM)

for obj in (ksp, b, A):
    obj.destroy()

if mesh.comm.rank == 0:
    exact = 2 * v0 / np.pi * np.cos(omega * t)
    error = np.abs(mean_v_t - exact).max() / (2 * v0 / np.pi)
    print(f"Largest error of the mean velocity, over its amplitude: "
          f"{error:.2%}", flush=True)

    plt.plot(t, exact, "k-", label="Exact")
    plt.plot(t[::20], mean_v_t[::20], "o", mfc="none",
             label="Material points")
    plt.xlabel("$t$")
    plt.ylabel(r"$\bar{v}$")
    plt.legend()
    plt.show()
