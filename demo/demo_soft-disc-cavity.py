# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# A soft elastic disc in a lid driven cavity: the flow carries the disc
# around the cavity and flattens it against the lid, and the disc pushes
# back on the flow.
#
# The fluid and the solid are both incompressible, of one density and
# one viscosity, so one velocity $u$ and one pressure $p$ describe both,
#
# $$
#   \rho \left( \frac{\partial u}{\partial t} + u \cdot \nabla u \right)
#   = \nabla \cdot \left( 2 \mu \, \varepsilon(u) - p I + \sigma_e \right),
#   \qquad \nabla \cdot u = 0,
# $$
#
# in which the elastic stress $\sigma_e = G (F F^T - I)$ of a
# neo-Hookean solid is that of the disc, and vanishes in the fluid.
#
# The mesh is fixed, and the flow is solved on it. The particles are the
# disc: each is a piece of it, of volume $V_p$, that carries its
# position $x_p$ and its deformation gradient $F_p$ as it moves from
# cell to cell. There is no moving mesh, no interface to track and no
# condition to impose between the fluid and the solid: the velocity is
# continuous across the surface of the disc, which is that the fluid
# does not slip over it.
#
# The deformation gradient of an incompressible solid has $\det F = 1$,
# and a particle keeps it only if the divergence of the velocity that
# deforms it vanishes at each point, not just on average over the mesh.
# The Scott-Vogelius element gives such a velocity.
#
# The problem is that of Zhao, Freund and Moser, J. Comput. Phys. 227
# (2008), which Sugiyama et al., J. Comput. Phys. 230 (2011), repeat.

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


def create_split_unit_square(comm, n):
    # The triangles of a mesh of the unit square, each split in three
    # at its centroid. The first process creates the cells, which are
    # then shared among the processes, each with the cells across the
    # facets of its own as ghosts, so that particles are handed from
    # process to process directly.
    x, cells = np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    if comm.rank == 0:
        triangles = dolfinx.mesh.create_unit_square(MPI.COMM_SELF, n, n)
        vertices = triangles.geometry.dofmaps[0]
        x = triangles.geometry.x[:, :2]
        centroids = len(x) + np.arange(len(vertices))
        cells = np.vstack([
            np.c_[vertices[:, i], vertices[:, (i + 1) % 3], centroids]
            for i in range(3)]).astype(np.int64)
        x = np.vstack([x, x[vertices].mean(axis=1)])
    return dolfinx.mesh.create_mesh(
        comm, cells, basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)),
        x, partitioner=dolfinx.mesh.create_cell_partitioner(
            dolfinx.mesh.GhostMode.shared_facet, 2))


n = 32
h = 1.0 / n
mesh = create_split_unit_square(MPI.COMM_WORLD, n)

# The density, the viscosity and the shear modulus of the disc
rho, mu, G = 1.0, 0.01, 0.1

# The particles of the disc lie on rings about its centre, $h / 8$
# apart, which is some ten to each triangle. Each holds the volume
# $V_p$ of its piece of the disc. The first process generates the
# points. Each is then found in the mesh, and becomes a particle of the
# process that owns its cell.
xp, volumes = np.zeros((0, 2)), np.zeros(0)
if mesh.comm.rank == 0:
    xp, volumes = leopart.generation.disc([0.6, 0.5], 0.2, h / 8)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
ptcls = leopart.Particles.from_points(
    mesh, tree, global_tree, xp, {"volume": volumes})
pprint(f"num particles: {ptcls.num_particles}")

# The deformation gradient of each particle. The disc starts undeformed.
F_property = ptcls.add_property("F", [2, 2])
F_property.array[:] = np.eye(2)

# The particles' properties as coefficients of forms, and the measure
# of a sum over the particles
dp = leopart.forms.particle_measure(mesh, ptcls)
volume = ParticleCoefficient(mesh, ptcls, "volume")
F_p = ParticleCoefficient(mesh, ptcls, "F")
x = ufl.SpatialCoordinate(mesh)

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

# The time step is a sixth of the time that the lid takes to pass an
# unsplit triangle, of side $h$. The elastic waves of the disc, of
# speed $(G / \rho)^{1/2}$, are three times slower.
t_max = 8.0
n_steps = round(t_max / (h / 6))
dt = t_max / n_steps

# Each time step is one linear solve: the viscous stress and the
# pressure are implicit, and the convection and the elastic stress
# explicit, so that the matrix is the same at every step and is
# factorised once.
a = dolfinx.fem.form(
    rho / dt * ufl.inner(u, v) * ufl.dx
    + 2 * mu * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) * ufl.dx
    - p * ufl.div(v) * ufl.dx - q * ufl.div(u) * ufl.dx)
L = dolfinx.fem.form(
    rho / dt * ufl.inner(u_h, v) * ufl.dx
    - rho * ufl.inner(ufl.grad(u_h) * u_h, v) * ufl.dx)

# The lid moves to the right at unit speed, and the other walls are
# still
fdim = mesh.topology.dim - 1
lid_facets = dolfinx.mesh.locate_entities_boundary(
    mesh, fdim, lambda x: np.isclose(x[1], 1.0))
wall_facets = dolfinx.mesh.locate_entities_boundary(
    mesh, fdim, lambda x: (np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
                           | np.isclose(x[1], 0.0)))
u_lid, u_wall = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
u_lid.interpolate(lambda x: np.stack([np.ones_like(x[0]),
                                      np.zeros_like(x[0])]))
bcs = [
    dolfinx.fem.dirichletbc(
        u_lid, dolfinx.fem.locate_dofs_topological(
            (W.sub(0), V), fdim, lid_facets), W.sub(0)),
    dolfinx.fem.dirichletbc(
        u_wall, dolfinx.fem.locate_dofs_topological(
            (W.sub(0), V), fdim, wall_facets), W.sub(0))]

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
# The force of the disc on the flow is
#
# $$
#   f(v) = -\int_\Omega \sigma_e : \nabla v \, \mathrm{d}x
#   \approx -\sum_p V_p \, G (F_p F_p^T - I) : \nabla v(x_p),
# $$
#
# over the disc $\Omega$ as it is now, as a sum over the particles. A
# particle keeps its volume, since the solid is incompressible. The sum
# is over the particles in the velocity's space, and takes its place in
# the right hand side of the flow by that space's degrees of freedom in
# the mixed space.
v_V = ufl.TestFunction(V)
sigma_e = G * (F_p * F_p.T - ufl.Identity(2))
force = form(-volume * ufl.inner(sigma_e, ufl.grad(v_V)) * dp)
f_h = dolfinx.fem.Function(V)

# ## From the mesh to the particles
#
# The particles move with the flow and deform by its gradient,
#
# $$
#   \frac{\mathrm{d} x_p}{\mathrm{d} t} = u_h(x_p), \qquad
#   \frac{\mathrm{d} F_p}{\mathrm{d} t} = \nabla u_h(x_p) \, F_p.
# $$
rates = {"x": expression(u_h, ptcls),
         "F": expression(ufl.grad(u_h) * F_p, ptcls)}
shapes = {"x": [2], "F": [2, 2]}


def values(name):
    # The position or the deformation gradient of the particles now
    return ptcls.x.array if name == "x" else ptcls.property(name).array


# The fourth order Runge-Kutta method, by its Butcher tableau,
# integrates the particles' positions and deformation gradients over a
# time step, in the velocity at its end. For each of the two, the
# particles hold its value at the start of the time step and its rate of
# change at each stage.
tableau = leopart.advect.tableaus.order4.classic()
num_stages = len(tableau.b)
start = {name: ptcls.add_property(f"{name}_start", shape)
         for name, shape in shapes.items()}
stage_rates = {name: [ptcls.add_property(f"{name}_rate_{i}", shape)
                      for i in range(num_stages)]
               for name, shape in shapes.items()}


def set_state(weights):
    # Each of the position and the deformation gradient is its value at
    # the start of the time step and the time step times a weighted sum
    # of its rates of change at the stages. The particles then carry
    # their properties from cell to cell and from process to process.
    for name in rates:
        values(name)[:] = start[name].array + dt * sum(
            weight * rate.array
            for weight, rate in zip(weights, stage_rates[name]))
    ptcls.relocate(mesh, tree, global_tree)


# The centre of the disc and its elastic energy
disc_volume = form(volume * dp)
centre = [form(volume * x[i] * dp) for i in range(2)]
energy_density = G / 2 * (ufl.inner(F_p, F_p) - 2)
elastic = form(volume * energy_density * dp)

# The particles' positions and elastic energy densities at times through
# the run, gathered on the first process to plot
energy_property = ptcls.add_property("energy", ())
new_energy = expression(energy_density, ptcls)
snapshots = []


def total(M):
    return mesh.comm.allreduce(leopart.forms.assemble_scalar(M), op=MPI.SUM)


def snapshot(t):
    energy_property.interpolate(new_energy)
    data = mesh.comm.gather(np.c_[ptcls.x.array, energy_property.array])
    if mesh.comm.rank == 0:
        snapshots.append((t, np.vstack(data)))


largest_drift = 0.0
steps_per_unit_time = round(n_steps / t_max)
for j in range(1, n_steps + 1):
    # The force of the disc, where its particles are now
    f_h.x.array[:] = 0.0
    leopart.forms.assemble_vector(f_h.x.array, force)

    # The velocity and the pressure at the end of the time step
    b.x.array[:] = 0.0
    dolfinx.fem.assemble_vector(b.x.array, L)
    b.x.array[V_to_W] += f_h.x.array
    dolfinx.fem.apply_lifting(b.x.array, [a], [bcs])
    b.x.scatter_reverse(dolfinx.la.InsertMode.add)
    for bc in bcs:
        bc.set(b.x.array)
    solver.solve(b.x.petsc_vec, w_h.x.petsc_vec)
    w_h.x.scatter_forward()
    u_h.x.array[:] = w_h.x.array[V_to_W]

    # The particles move and deform in that velocity. Each stage starts
    # from the rates of change of the stages before it, and the time
    # step ends with those of all of them.
    for name in rates:
        start[name].array[:] = values(name)
    for i in range(num_stages):
        set_state(tableau.a[i, :i])
        for name, rate in rates.items():
            stage_rates[name][i].interpolate(rate)
    set_state(tableau.b)

    # The particles' volumes change only by the error of the Runge-Kutta
    # method
    det_F = np.linalg.det(F_property.array.reshape(-1, 2, 2))
    largest_drift = max(largest_drift, np.abs(det_F - 1).max(initial=0.0))

    if j % steps_per_unit_time == 0:
        pprint(f"Time step {j}, t = {j * dt:.2f}", rank=0)
        snapshot(j * dt)

largest_drift = mesh.comm.allreduce(largest_drift, op=MPI.MAX)
centre_x, centre_y = (total(M) / total(disc_volume) for M in centre)
pprint(f"Centre of the disc at t = {t_max:g}:           "
       f"({centre_x:.4f}, {centre_y:.4f})", rank=0)
pprint(f"Elastic energy of the disc:              {total(elastic):.3e}",
       rank=0)
pprint(f"Largest |det F - 1| of a particle:       {largest_drift:.2e}",
       rank=0)

# Plot the particles coloured by their elastic energy density
if mesh.comm.rank == 0:
    fig, axes = plt.subplots(
        2, len(snapshots) // 2, figsize=(14, 7), layout="constrained")
    vmax = max(np.percentile(data[:, 2], 99) for _, data in snapshots)
    for ax, (t, data) in zip(axes.ravel(), snapshots, strict=True):
        points = ax.scatter(*data[:, :2].T, c=data[:, 2], s=1,
                            vmin=0.0, vmax=vmax)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
               title=f"t = {t:.0f}")
    fig.colorbar(points, ax=axes, label="Elastic energy density")
    plt.show()
