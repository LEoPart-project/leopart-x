# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# The Rayleigh-Taylor instability of a buoyant layer under a dense
# one: the layer rises along one side of the box as a plume, spreads
# under the lid and is stirred into the fluid above.
#
# The two fluids are incompressible, of one viscosity, and so slow
# that their inertia does not matter. The velocity $u$ and the pressure
# $p$ are those of Stokes flow,
#
# $$
#   -\nabla \cdot \left( 2 \varepsilon(u) \right) + \nabla p
#   = \mathrm{Rb} \, C \, \hat{y}, \qquad \nabla \cdot u = 0,
# $$
#
# in which the composition $C$ is one in the buoyant fluid and zero in
# the dense one, and moves with the flow without diffusing.
#
# The mesh is fixed, and the flow is solved on it. The particles are
# the buoyant fluid: each is a piece of it, of volume $V_p$, that
# carries its position $x_p$ as it moves from cell to cell. There is no
# composition on the mesh, so none of it is lost or smeared, however
# thin the buoyant fluid is drawn.
#
# The volume of buoyant fluid in any part of the box is the sum of the
# volumes of the particles there, which holds for as long as the
# velocity that moves them has no divergence at any point, not just on
# average over the mesh. The Scott-Vogelius element gives such a
# velocity.
#
# The problem is the isoviscous case of van Keken et al., J. Geophys.
# Res. 102 (1997), a benchmark of codes for convection in the Earth's
# mantle.

from mpi4py import MPI
from petsc4py import PETSc

import matplotlib.pyplot as plt
import numpy as np

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl
from leopart.forms import ParticleCoefficient, form


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


n = 32
h = 1.0 / n

# The width of the box, of unit height, the depth of the buoyant layer
# and the amplitude of the perturbation of its surface
width, depth, amplitude = 0.9142, 0.2, 0.02
Rb = 1.0

# The triangles of a mesh of the box, each split in three at its
# centroid. Each process has the cells across the facets of its own as
# ghosts, so that particles are handed from process to process directly.
mesh = leopart.mesh.barycentric_split(dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[0.0, 0.0], [width, 1.0]], [n, n]))

# The particles fill the buoyant layer, under the surface
# $y = 0.2 + 0.02 \cos(\pi x / 0.9142)$, in columns $h / 8$ apart. Each
# column is of as many particles, evenly spaced from the bottom of the
# box to the surface, and each particle holds the volume $V_p$ of its
# piece of the column. The first process generates the points. Each is
# then found in the mesh, and becomes a particle of the process that
# owns its cell.
xp, volumes = np.zeros((0, 2)), np.zeros(0)
if mesh.comm.rank == 0:
    nx, ny = round(width / (h / 8)), round(depth / (h / 8))
    column, fraction = (a.ravel() for a in np.meshgrid(
        (np.arange(nx) + 0.5) * width / nx, (np.arange(ny) + 0.5) / ny,
        indexing="ij"))
    surface = depth + amplitude * np.cos(np.pi * column / width)
    xp = np.ascontiguousarray(np.c_[column, fraction * surface])
    volumes = surface * width / (nx * ny)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
ptcls = leopart.Particles.from_points(
    mesh, tree, global_tree, xp, {"volume": volumes})
pprint("Number of particles:",
       mesh.comm.allreduce(ptcls.num_particles, op=MPI.SUM), rank=0)

# The particles' volumes as a coefficient of forms, and the measure of
# a sum over the particles
dp = leopart.forms.particle_measure(mesh, ptcls)
volume = ParticleCoefficient(mesh, ptcls, "volume")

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

a = dolfinx.fem.form(
    2 * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) * ufl.dx
    - p * ufl.div(v) * ufl.dx - q * ufl.div(u) * ufl.dx)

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

# The matrix does not change with time, and is factorised once
A = dolfinx.fem.petsc.assemble_matrix(a, bcs=bcs)
A.assemble()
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

# ## From the particles to the mesh
#
# The buoyancy is a sum over the particles,
#
# $$
#   \int_\Omega \mathrm{Rb} \, C \, v_y \, \mathrm{d}x
#   \approx \sum_p V_p \, \mathrm{Rb} \, v_y(x_p),
# $$
#
# with no composition on the mesh in between.
buoyancy = form(Rb * volume * v[1] * dp)


def velocity(t=None):
    # The velocity of the flow that the particles drive from where they
    # are now. The flow has no memory, so the time does not enter.
    b.x.array[:] = 0.0
    leopart.forms.assemble_vector(b.x.array, buoyancy)
    b.x.scatter_reverse(dolfinx.la.InsertMode.add)
    for bc in bcs:
        bc.set(b.x.array)
    solver.solve(b.x.petsc_vec, w_h.x.petsc_vec)
    w_h.x.scatter_forward()
    u_h.x.array[:] = w_h.x.array[V_to_W]
    return u_h


# ## From the mesh to the particles
#
# The particles move with the flow, $\mathrm{d} x_p / \mathrm{d} t =
# u_h(x_p)$, by the fourth order Runge-Kutta method. Each of its stages
# asks for the velocity with the particles where that stage has put
# them, so the flow is solved at each stage.
tableau = leopart.advect.tableaus.order4.classic()
tableau.check_and_create_properties(ptcls)

# The root mean square velocity, by which the benchmark is measured
speed_squared = dolfinx.fem.form(ufl.inner(u_h, u_h) * ufl.dx)


def v_rms():
    return np.sqrt(mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(speed_squared), op=MPI.SUM) / width)


# The particles' positions at times through the run, gathered on the
# first process to plot
snapshot_times = [0.0, 500.0, 1000.0, 1500.0]
snapshots = []

# In a time step the fastest fluid crosses half of an unsplit triangle,
# of side $h$, so the time steps are long while the layer is nearly at
# rest and short while the plume rises
t, times, v_rms_values = 0.0, [], []
while True:
    velocity()
    times.append(t)
    v_rms_values.append(v_rms())
    if np.isclose(t, snapshot_times[len(snapshots)]):
        pprint(f"t = {t:.0f}, time step {len(times) - 1}, "
               f"rms velocity {v_rms_values[-1]:.3e}", rank=0)
        data = mesh.comm.gather(ptcls.x.array)
        if mesh.comm.rank == 0:
            snapshots.append((t, np.vstack(data)))
        else:
            snapshots.append(None)
        if len(snapshots) == len(snapshot_times):
            break

    max_speed = mesh.comm.allreduce(
        np.linalg.norm(u_h.x.array.reshape(-1, 2), axis=1).max(), op=MPI.MAX)
    dt = min(0.5 * h / max_speed, snapshot_times[len(snapshots)] - t)
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau, velocity, t, dt)
    t += dt

# The first peak of the root mean square velocity, as the plume rises,
# from the parabola through the largest value and its neighbours. Van
# Keken et al. report it as about 0.0031 at about t = 209.
times, v_rms_values = np.array(times), np.array(v_rms_values)
i = np.argmax(v_rms_values)
parabola = np.polyfit(times[i - 1:i + 2], v_rms_values[i - 1:i + 2], 2)
t_peak = -parabola[1] / (2 * parabola[0])
pprint(f"Largest rms velocity: {np.polyval(parabola, t_peak):.6f} "
       f"at t = {t_peak:.1f}", rank=0)

# Plot the buoyant fluid, and the root mean square velocity
if mesh.comm.rank == 0:
    fig, axes = plt.subplots(
        1, len(snapshots) + 1, figsize=(16, 3.6), layout="constrained",
        width_ratios=[1] * len(snapshots) + [1.6])
    for ax, (t, x) in zip(axes, snapshots, strict=False):
        ax.scatter(*x.T, s=1, linewidths=0)
        ax.set(xlim=(0, width), ylim=(0, 1), aspect="equal",
               xticks=[], yticks=[], title=f"t = {t:.0f}")
    axes[-1].plot(times, v_rms_values)
    axes[-1].set(xlabel="t", ylabel="Root mean square velocity",
                 xlim=(0, times[-1]), ylim=(0, None))
    plt.show()
