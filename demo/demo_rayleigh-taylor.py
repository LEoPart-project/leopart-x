# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# The Rayleigh-Taylor instability of a buoyant layer under a dense
# one, ten times as viscous: the layer rises along one side of the box
# as a plume, spreads under the lid and is stirred into the fluid
# above.
#
# The two fluids are incompressible, and so slow that their inertia
# does not matter. The velocity $u$ and the pressure $p$ are those of
# Stokes flow,
#
# $$
#   -\nabla \cdot \left( 2 \eta(C) \, \varepsilon(u) \right) + \nabla p
#   = \mathrm{Rb} \, C \, \hat{y}, \qquad \nabla \cdot u = 0,
# $$
#
# in which the composition $C$ is one in the buoyant fluid and zero in
# the dense one, and moves with the flow without diffusing,
#
# $$
#   \frac{\partial C}{\partial t} + u \cdot \nabla C = 0.
# $$
#
# A mesh smears a composition that it carries this way. Particles do
# not: each holds the composition of the fluid that it started in, and
# keeps it as it moves from cell to cell. The mesh is fixed, and the
# flow is solved on it, with the buoyancy and the viscosity of the
# composition that the particles of each cell give it.
#
# The particles of a cell stand for its fluid only for as long as they
# fill it evenly, which they do if the velocity that moves them has no
# divergence at any point, not just on average over the mesh. The
# Scott-Vogelius element gives such a velocity.
#
# The problem is that of van Keken et al., J. Geophys. Res. 102 (1997),
# with a viscosity ratio of 0.1, a benchmark of codes for convection in
# the Earth's mantle.

from mpi4py import MPI
from petsc4py import PETSc

import matplotlib.pyplot as plt
import numpy as np

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


n = 40
h = 1.0 / n

# The width of the box, of unit height, the depth of the buoyant layer
# and the amplitude of the perturbation of its surface
width, depth, amplitude = 0.9142, 0.2, 0.02

# The buoyancy number, and the viscosities of the dense and of the
# buoyant fluid
Rb, eta_dense, eta_buoyant = 1.0, 1.0, 0.1


def surface(x):
    return depth + amplitude * np.cos(np.pi * x[0] / width)


# A mesh of the box, with an edge of its cells at the depth of the
# layer. Its nodes move up and down, those at the depth of the layer to
# the surface of the layer and those at the bottom and the top of the
# box not at all, so that each cell is in one fluid or the other.
base_mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[0.0, 0.0], [width, 1.0]], [n, n])
x = base_mesh.geometry.x
x[:, 1] += (x[:, 1] * (1 - x[:, 1]) / (depth * (1 - depth))
            * (surface(x.T) - depth))

# The triangles of that mesh, each split in three at its centroid. Each
# process has the cells across the facets of its own as ghosts, so that
# particles are handed from process to process directly.
mesh = leopart.mesh.barycentric_split(base_mesh)

# ## The composition
#
# The composition on the mesh is constant in each cell, and at first is
# that of the fluid that the cell is in
Q = dolfinx.fem.functionspace(mesh, ("DG", 0))
C = dolfinx.fem.Function(Q)
C.interpolate(lambda x: np.where(x[1] < surface(x), 1.0, 0.0))
C.x.scatter_forward()

# Twenty particles at random positions in each cell, each with the
# composition of its cell
xp, cells = leopart.generation.mesh_fill(mesh, 20, seed=1)
ptcls = leopart.Particles(mesh.comm, xp, cells)
C_p = ptcls.add_property("C", ())
leopart.transfer.transfer_to_particles(ptcls, C_p, C)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
pprint("Number of particles:",
       mesh.comm.allreduce(ptcls.num_particles, op=MPI.SUM), rank=0)

# ## The flow
#
# The velocity is continuous and quadratic in each cell and the
# pressure linear in each cell and discontinuous between them: the
# Scott-Vogelius element, which is stable on triangles split at their
# centroids. The divergence of a velocity is in the pressure's space,
# so that of the solution vanishes at each point.
cell = mesh.basix_cell()
W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([
    basix.ufl.element("Lagrange", cell, 2, shape=(2,)),
    basix.ufl.element("DG", cell, 1)]))
V, V_to_W = W.sub(0).collapse()
u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
w_h, b = dolfinx.fem.Function(W), dolfinx.fem.Function(W)
u_h = dolfinx.fem.Function(V)

# The viscosity of a cell is the mean of those of the two fluids,
# weighted by the composition
eta = eta_dense + (eta_buoyant - eta_dense) * C
a = dolfinx.fem.form(
    2 * eta * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) * ufl.dx
    - p * ufl.div(v) * ufl.dx - q * ufl.div(u) * ufl.dx)
L = dolfinx.fem.form(Rb * C * v[1] * ufl.dx)

# The fluid sticks to the bottom and the top of the box, and slips
# along its sides without passing through them
fdim = mesh.topology.dim - 1
ends = dolfinx.mesh.locate_entities_boundary(
    mesh, fdim, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0))
sides = dolfinx.mesh.locate_entities_boundary(
    mesh, fdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], width))
zero = dolfinx.fem.Constant(mesh, 0.0)
W_x, W_y = W.sub(0).sub(0), W.sub(0).sub(1)
bcs = [
    dolfinx.fem.dirichletbc(zero, dolfinx.fem.locate_dofs_topological(
        W_x, fdim, np.union1d(ends, sides)), W_x),
    dolfinx.fem.dirichletbc(zero, dolfinx.fem.locate_dofs_topological(
        W_y, fdim, ends), W_y)]

A = dolfinx.fem.petsc.create_matrix(a)
solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A)
solver.setType("preonly")
solver.getPC().setType("lu")
solver.getPC().setFactorSolverType("mumps")

# The pressure is known up to a constant, which the factorisation
# leaves out
solver.getPC().setFactorSetUpSolverType()
solver.getPC().getFactorMatrix().setMumpsIcntl(icntl=24, ival=1)
solver.getPC().getFactorMatrix().setMumpsIcntl(icntl=25, ival=0)


def solve_flow():
    """Solve for the flow that the particles drive from where they are"""
    # From the particles to the mesh: the composition of a cell is the
    # mean of those of its particles
    leopart.transfer.transfer_to_function(C, ptcls, C_p)

    # The viscosity has changed with the composition, and the matrix
    # with it
    A.zeroEntries()
    dolfinx.fem.petsc.assemble_matrix(A, a, bcs=bcs)
    A.assemble()

    b.x.array[:] = 0.0
    dolfinx.fem.assemble_vector(b.x.array, L)
    b.x.scatter_reverse(dolfinx.la.InsertMode.add)
    for bc in bcs:
        bc.set(b.x.array)
    solver.solve(b.x.petsc_vec, w_h.x.petsc_vec)
    w_h.x.scatter_forward()
    u_h.x.array[:] = w_h.x.array[V_to_W]


# ## From the mesh to the particles
#
# The particles move with the flow, $\mathrm{d} x_p / \mathrm{d} t =
# u_h(x_p)$, by the midpoint rule. At each of its two stages the flow is
# that of the particles where the stage has put them. The first stage
# has them where the step starts, for which the flow is solved already,
# to choose the time step.
stepper = leopart.advect.RungeKutta(
    ptcls, leopart.advect.tableaus.order2.explicit_midpoint(), {"x": u_h})


def update_flow(i, t):
    """Solve for the flow at stage `i` of a time step, if not the first"""
    if i > 0:
        solve_flow()


# The root mean square velocity, by which the benchmark is measured,
# and the volume of the buoyant fluid on the mesh
speed_squared = dolfinx.fem.form(ufl.inner(u_h, u_h) * ufl.dx)
buoyant_volume = dolfinx.fem.form(C * ufl.dx)


def integral(M):
    return mesh.comm.allreduce(dolfinx.fem.assemble_scalar(M), op=MPI.SUM)


# The positions of the particles of the buoyant fluid at times through
# the run, gathered on the first process to plot
snapshot_times = [0.0, 50.0, 100.0, 150.0]
snapshots = []

# In a time step the fastest fluid crosses an unsplit triangle, of side
# $h$, so the time steps are long while the layer is nearly at rest and
# short while the plume rises
initial_volume = integral(buoyant_volume)
t, times, v_rms = 0.0, [], []
while True:
    solve_flow()
    times.append(t)
    v_rms.append(np.sqrt(integral(speed_squared) / width))
    if np.isclose(t, snapshot_times[len(snapshots)]):
        pprint(f"t = {t:.0f}, time step {len(times) - 1}, "
               f"rms velocity {v_rms[-1]:.3e}", rank=0)
        data = mesh.comm.gather(ptcls.x.array[C_p.array > 0.5])
        snapshots.append(
            (t, np.vstack(data) if mesh.comm.rank == 0 else None))
        if len(snapshots) == len(snapshot_times):
            break

    max_speed = mesh.comm.allreduce(
        np.linalg.norm(u_h.x.array.reshape(-1, 2), axis=1).max(), op=MPI.MAX)
    dt = min(h / max_speed, snapshot_times[len(snapshots)] - t)
    stepper.step(mesh, tree, global_tree, t, dt, update_flow)
    t += dt

# The peak of the root mean square velocity, as the plume rises, from
# the parabola through the largest value and its neighbours. Van Keken
# et al. report it as about 0.0095 at about t = 72. The peak here is 2%
# below that, and closes on it as the mesh is refined: with four stages
# to a time step and half its length, 20, 40 and 80 cells across the
# box give 0.00917, 0.00931 and 0.00938.
times, v_rms = np.array(times), np.array(v_rms)
i = np.argmax(v_rms)
parabola = np.polyfit(times[i - 1:i + 2], v_rms[i - 1:i + 2], 2)
t_peak = -parabola[1] / (2 * parabola[0])
pprint(f"Largest rms velocity: {np.polyval(parabola, t_peak):.6f} "
       f"at t = {t_peak:.1f}", rank=0)

# The composition of a cell is that of its particles, and not of the
# fluid that has passed through it, so the volume of buoyant fluid on
# the mesh is not held exactly
change = integral(buoyant_volume) / initial_volume - 1
pprint(f"Change of the volume of buoyant fluid: {100 * change:+.2f}%",
       rank=0)

# Plot the buoyant fluid, and the root mean square velocity
if mesh.comm.rank == 0:
    fig, axes = plt.subplots(
        1, len(snapshots) + 1, figsize=(16, 3.6), layout="constrained",
        width_ratios=[1] * len(snapshots) + [1.6])
    for ax, (t, x) in zip(axes, snapshots, strict=False):
        ax.scatter(*x.T, s=0.5, linewidths=0)
        ax.set(xlim=(0, width), ylim=(0, 1), aspect="equal",
               xticks=[], yticks=[], title=f"t = {t:.0f}")
    axes[-1].plot(times, v_rms)
    axes[-1].set(xlabel="t", ylabel="Root mean square velocity",
                 xlim=(0, times[-1]), ylim=(0, None))
    plt.show()
