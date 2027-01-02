# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# A soft elastic disc squeezes through a constriction: the pressure
# drop along a channel pushes the disc into a throat narrower than
# itself, through which it passes by deforming.
#
# This is a simplified model of a cell passing through a narrow
# capillary, or through a microfluidic device that sorts cells by how
# easily they deform: the stiffer the cell, the longer it takes to pass.
# The disc is elastic throughout, as a gel bead is, where a red blood
# cell is a thin membrane around a liquid. The model is also two
# dimensional, its walls are rigid, and its parameters are dimensionless
# and not those of a particular cell.
#
# The flow is slow, so inertia is negligible. The fluid and the solid
# are both incompressible and of one viscosity, so one velocity $u$ and
# one pressure $p$ describe both,
#
# $$
#   -\nabla \cdot \left( 2 \mu \, \varepsilon(u) - p I + \sigma_e \right)
#   = 0, \qquad \nabla \cdot u = 0,
# $$
#
# in which the elastic stress $\sigma_e = G (F F^T - I)$ of a
# neo-Hookean solid is that of the disc, and vanishes in the fluid.
#
# The mesh is fixed and fits the walls of the channel. The particles are
# the disc: each is a piece of it, of volume $V_p$, that carries its
# position $x_p$ and its deformation gradient $F_p$ from cell to cell,
# and acts on the fluid over the whole of its deformed shape.
# The velocity is continuous across the surface of the disc, so the
# fluid does not slip over it, and vanishes at the walls, so a film of
# fluid stays between them and the disc.
#
# The channel is driven by the pressure at its ends and not by a given
# flow through it, so that the disc is free to hold up the flow.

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


# The viscosity, the shear modulus of the disc and the pressure drop
# along the channel. With the shape of the channel, the ratio of the
# pressure drop to the shear modulus is all that the path of the disc
# depends on. The viscosity sets how long it takes.
mu, G, pressure_drop = 1.0, 1.0, 10.0

# The disc has unit diameter. The channel is twice as wide, and its
# throat narrower than the disc.
radius = 0.5
half_length, half_width, half_throat, throat_reach = 4.0, 1.0, 0.4, 2.0

# The centre of the disc starts at the first of these, and is timed
# between the other two
x_start, x_enter, x_leave = -2.5, -2.0, 2.0

# Squares of the mesh across the channel, the spacing of the particles
# relative to the side of a square, and the time step relative to the
# time that the fastest fluid takes to cross one.
#
# The force of the disc is a sum over points of it, and needs several in
# each triangle. The triangles are thin in the throat, and the disc is
# stretched there, which moves its particles apart. So each particle is
# spread over its shape, by this number of points along each edge.
n = 12
particle_spacing = 1 / 12
points_per_edge = 2
cfl = 0.25

# The time by which the disc must have passed, since one too stiff for
# the throat may never do so. The time it takes is proportional to the
# viscosity over the pressure drop, and is some 200 times that here.
t_max = 1000 * mu / pressure_drop


def wall(x):
    # The distance of the walls from the centreline
    bump = np.where(np.abs(x) < throat_reach,
                    0.5 * (1 + np.cos(np.pi * x / throat_reach)), 0.0)
    return half_width - (half_width - half_throat) * bump


# The triangles of a mesh of a rectangle, moved to fit the channel, so
# that they are thinnest in the throat, and each then split in three at
# its centroid. Each square of the rectangle is cut along both of its
# diagonals, which makes the mesh symmetric about the centreline. With
# one diagonal the triangles all lean one way, and the disc leaves the
# throat tilted.
h = 2 * half_width / n
rectangle = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-half_length, -half_width], [half_length, half_width]],
    [round(2 * half_length / h), n],
    diagonal=dolfinx.mesh.DiagonalType.crossed)
rectangle.geometry.x[:, 1] *= wall(rectangle.geometry.x[:, 0]) / half_width
mesh = leopart.mesh.barycentric_split(rectangle)

# The particles of the disc lie on rings about its centre. The first
# process generates them, and each becomes a particle of the process
# that owns its cell.
xp, volumes = np.zeros((0, 2)), np.zeros(0)
if mesh.comm.rank == 0:
    xp, volumes = leopart.generation.disc(
        [x_start, 0.0], radius, particle_spacing * h)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
ptcls = leopart.Particles.from_points(
    mesh, tree, global_tree, xp, {"volume": volumes})
pprint("Number of particles:",
       mesh.comm.allreduce(ptcls.num_particles, op=MPI.SUM), rank=0)

# The volume of each particle, and its deformation gradient. The disc
# starts undeformed.
volume_property = ptcls.property("volume")
F_property = ptcls.add_property("F", [2, 2])
F_property.array[:] = np.eye(2)

# The particles' properties as coefficients of forms, and the measure
# of a sum over the particles
dp = leopart.forms.particle_measure(mesh, ptcls)
volume = ParticleCoefficient(mesh, ptcls, "volume")
F_p = ParticleCoefficient(mesh, ptcls, "F")
x = ufl.SpatialCoordinate(mesh)

# ## The shapes of the particles
#
# Each particle starts as a square of its volume, with the edges
# $V_p^{1/2} I$, and deforms to a parallelogram with the edges
# $V_p^{1/2} F_p$. Its $m$ points $x_{pq}$ are spread evenly over that.
# They are particles too, and carry the deformation gradient of theirs
# and an equal share $V_p / m$ of its volume.
subparticles = leopart.subparticles.SubParticles(ptcls, points_per_edge)
points = subparticles.points
edges_property = ptcls.add_property("edges", [2, 2])
new_edges = expression(ufl.sqrt(volume) * F_p, ptcls)
volume_q_property = points.add_property("volume", ())
F_q_property = points.add_property("F", [2, 2])
dq = leopart.forms.particle_measure(mesh, points)
volume_q = ParticleCoefficient(mesh, points, "volume")
F_q = ParticleCoefficient(mesh, points, "F")

# ## The flow
#
# The Scott-Vogelius element: the velocity is continuous and quadratic
# in each cell, and the pressure linear in each cell and discontinuous
# between them. The divergence of the velocity vanishes at each point,
# so $\det F$ of a particle departs from one only by the error of the
# time stepping.
cell = mesh.basix_cell()
W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([
    basix.ufl.element("Lagrange", cell, 2, shape=(2,)),
    basix.ufl.element("DG", cell, 1)]))
u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
w_h, b = dolfinx.fem.Function(W), dolfinx.fem.Function(W)
u_h, _ = ufl.split(w_h)

# The pressure falls from the pressure drop at the inlet to zero at the
# outlet. The walls do not feel it, since the velocity vanishes there.
end_pressure = pressure_drop * (half_length - x[0]) / (2 * half_length)
normal = ufl.FacetNormal(mesh)

# The matrix is the same at all times and is factorised once
a = dolfinx.fem.form(
    2 * mu * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) * ufl.dx
    - p * ufl.div(v) * ufl.dx - q * ufl.div(u) * ufl.dx)
L = dolfinx.fem.form(-end_pressure * ufl.inner(normal, v) * ufl.ds)

# The fluid is still at the walls, and passes the ends of the channel
# along it
fdim = mesh.topology.dim - 1
mesh.topology.create_connectivity(fdim, mesh.topology.dim)
exterior_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
end_facets = dolfinx.mesh.locate_entities_boundary(
    mesh, fdim, lambda x: np.isclose(np.abs(x[0]), half_length))
wall_facets = np.setdiff1d(exterior_facets, end_facets)
zero = dolfinx.fem.Constant(mesh, 0.0)
W_x, W_y = W.sub(0).sub(0), W.sub(0).sub(1)
bcs = [
    dolfinx.fem.dirichletbc(zero, dolfinx.fem.locate_dofs_topological(
        W_x, fdim, wall_facets), W_x),
    dolfinx.fem.dirichletbc(zero, dolfinx.fem.locate_dofs_topological(
        W_y, fdim, exterior_facets), W_y)]

A = dolfinx.fem.petsc.assemble_matrix(a, bcs=bcs)
A.assemble()
solver = PETSc.KSP().create(mesh.comm)
solver.setOperators(A)
solver.setType("preonly")
solver.getPC().setType("lu")
solver.getPC().setFactorSolverType("mumps")

# ## From the particles to the mesh
#
# The force of the disc on the flow is a sum over the points of the
# particles,
#
# $$
#   f(v) = -\int_\Omega \sigma_e : \nabla v \, \mathrm{d}x
#   \approx -\sum_p \sum_q \frac{V_p}{m} \,
#   G (F_p F_p^T - I) : \nabla v(x_{pq}),
# $$
#
# over the disc $\Omega$ as it is now.
sigma_e = G * (F_q * F_q.T - ufl.Identity(2))
force = form(-volume_q * ufl.inner(sigma_e, ufl.grad(v)) * dq)


def place_points():
    # Spread the points over the shapes of the particles as they are now.
    # They take their properties before they are relocated, since that
    # may move them to other processes than their particles. A point past
    # a wall stops at it.
    edges_property.interpolate(new_edges)
    subparticles.place(edges_property.array)
    parent = points.property("parent_index").array
    volume_q_property.array[:] = (
        volume_property.array[parent] / points_per_edge**2)
    F_q_property.array[:] = F_property.array[parent]
    points.relocate(mesh, tree, global_tree, stop_facets=wall_facets)


def solve_flow():
    # The flow that the pressure drop and the disc drive, with the
    # particles where they are now
    place_points()
    b.x.array[:] = 0.0
    dolfinx.fem.assemble_vector(b.x.array, L)
    leopart.forms.assemble_vector(b.x.array, force)
    b.x.scatter_reverse(dolfinx.la.InsertMode.add)
    for bc in bcs:
        bc.set(b.x.array)
    solver.solve(b.x.petsc_vec, w_h.x.petsc_vec)
    w_h.x.scatter_forward()


# ## From the mesh to the particles
#
# The particles move with the flow and deform by the mean of its gradient
# over their points,
#
# $$
#   \frac{\mathrm{d} x_p}{\mathrm{d} t} = u_h(x_p), \qquad
#   \frac{\mathrm{d} F_p}{\mathrm{d} t} =
#   \left( \frac{1}{m} \sum_q \nabla u_h(x_{pq}) \right) F_p.
# $$
grad_u_property = ptcls.add_property("grad u", [2, 2])
grad_u_q_property = points.add_property("grad u", [2, 2])
new_grad_u = expression(ufl.grad(u_h), points)
grad_u_p = ParticleCoefficient(mesh, ptcls, "grad u")
rates = {"x": expression(u_h, ptcls), "F": expression(grad_u_p * F_p, ptcls)}

# The fourth order Runge-Kutta method advances both together. The flow
# depends on both, so it is solved at each stage, and its gradient
# averaged, before the rates of change are evaluated.
tableau = leopart.advect.tableaus.order4.classic()
stepper = leopart.advect.RungeKutta(ptcls, tableau, rates)

# ## The balance of energy
#
# The work of the pressure at the inlet is dissipated by viscosity or
# stored in the disc,
#
# $$
#   \int_{\mathrm{inlet}} \Delta p \, (-n \cdot u) \, \mathrm{d}s
#   = \int 2 \mu \, \varepsilon(u) : \varepsilon(u) \, \mathrm{d}x
#   + \frac{\mathrm{d}}{\mathrm{d} t} \sum_p V_p \frac{G}{2}
#   \left( F_p : F_p - 2 \right).
# $$
#
# The discretisation in space keeps this balance exactly, by the choice
# $v = u_h$, since the force and the rate of $F_p$ are sums over the same
# points, and since $\nabla \cdot u_h = 0$ at each. What is left over is
# the error of the time stepping.
eps_h = ufl.sym(ufl.grad(u_h))
pressure_power = dolfinx.fem.form(
    -end_pressure * ufl.inner(normal, u_h) * ufl.ds)
viscous_power = dolfinx.fem.form(
    2 * mu * ufl.inner(eps_h, eps_h) * ufl.dx)
energy_density = G / 2 * (ufl.inner(F_p, F_p) - 2)
elastic = form(volume * energy_density * dp)

# The centre of the disc
disc_volume = form(volume * dp)
moment = form(volume * x[0] * dp)


def total(M):
    assemble = (leopart.forms.assemble_scalar if isinstance(
        M, leopart.forms.Form) else dolfinx.fem.assemble_scalar)
    return mesh.comm.allreduce(assemble(M), op=MPI.SUM)


# The particles' positions and elastic energy densities as the centre
# of the disc passes some points of the channel, gathered on the first
# process to plot
energy_property = ptcls.add_property("energy", ())
new_energy = expression(energy_density, ptcls)
snapshot_points = [x_start, -0.8, 0.0, 0.8, x_leave]
snapshots = []


def snapshot(t):
    energy_property.interpolate(new_energy)
    data = mesh.comm.gather(np.c_[ptcls.x.array, energy_property.array])
    snapshots.append((t, np.vstack(data) if mesh.comm.rank == 0 else None))


# The time step is set by the fastest fluid at the start, which is in
# the throat, before the disc is there to hold it up
solve_flow()
V, V_to_W = W.sub(0).collapse()
max_speed = mesh.comm.allreduce(np.linalg.norm(
    w_h.x.array[V_to_W].reshape(-1, 2), axis=1).max(), op=MPI.MAX)
dt = cfl * h / max_speed

# The power of the pressure and that dissipated by viscosity at each stage
powers = np.zeros((tableau.num_stages, 2))


def update_stage(i, t):
    solve_flow()
    grad_u_q_property.interpolate(new_grad_u)
    subparticles.average(grad_u_q_property, grad_u_property)
    powers[i] = total(pressure_power), total(viscous_power)


t, times, centres = 0.0, [0.0], [total(moment) / total(disc_volume)]
work, dissipated = 0.0, 0.0
largest_drift, smallest_gap = 0.0, np.inf
snapshot(t)
while centres[-1] < x_leave:
    if t > t_max:
        msg = (f"The disc is at x = {centres[-1]:.2f} at t = {t:.1f}, and "
               "has not passed the constriction")
        raise RuntimeError(msg)
    stepper.step(mesh, tree, global_tree, t, dt, update_stage)
    # The energies are integrated in time by the weights of the stages
    work_step, dissipated_step = dt * tableau.b @ powers
    work += work_step
    dissipated += dissipated_step
    t += dt

    times.append(t)
    centres.append(total(moment) / total(disc_volume))
    det_F = np.linalg.det(F_property.array)
    largest_drift = max(largest_drift, np.abs(det_F - 1).max(initial=0.0))
    gap = wall(ptcls.x.array[:, 0]) - np.abs(ptcls.x.array[:, 1])
    smallest_gap = min(smallest_gap, gap.min(initial=np.inf))

    if centres[-1] >= snapshot_points[len(snapshots)]:
        pprint(f"Time step {len(times) - 1}, t = {t:.2f}, centre of the "
               f"disc at x = {centres[-1]:.2f}", rank=0)
        snapshot(t)

# The time between the two points converges as the mesh and the
# particles are refined together. With particles h / 12 apart, 8, 12, 16
# and 24 squares across the channel give 18.20, 18.35, 18.37 and 18.36.
# On 24 squares, particles h / 6, h / 8, h / 12, h / 16 and h / 24 apart
# give 18.15, 18.28, 18.36, 18.38 and 18.38. On 12 squares, one point for
# each particle in place of 2 x 2 gives 18.13, and 3 x 3 give 18.36.
transit_time = np.interp(x_leave, centres, times) - np.interp(
    x_enter, centres, times)
imbalance = abs(work - dissipated - total(elastic)) / work
largest_drift = mesh.comm.allreduce(largest_drift, op=MPI.MAX)
smallest_gap = mesh.comm.allreduce(smallest_gap, op=MPI.MIN)
pprint(f"Transit time:                        {transit_time:.4f}", rank=0)
pprint(f"Energy unaccounted for, of the work: {imbalance:.2e}", rank=0)
pprint(f"Largest |det F - 1| of a particle:   {largest_drift:.2e}", rank=0)
pprint(f"Smallest gap to the walls:           {smallest_gap:.4f}", rank=0)

# Plot the particles coloured by their elastic energy density, and the
# speed of the disc along the channel
if mesh.comm.rank == 0:
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 5), layout="constrained")
    x_wall = np.linspace(-half_length, half_length, 400)
    vmax = max(np.percentile(data[:, 2], 99) for _, data in snapshots)
    for ax, (t, data) in zip(axes.ravel(), snapshots, strict=False):
        for side in (-1, 1):
            ax.fill_between(x_wall, side * wall(x_wall),
                            side * 1.1 * half_width, color="0.6")
        dots = ax.scatter(*data[:, :2].T, c=data[:, 2], s=4,
                          vmin=0.0, vmax=vmax)
        ax.set(xlim=(-3.2, 3.2), ylim=(-1.1, 1.1), aspect="equal",
               title=f"t = {t:.1f}")
    fig.colorbar(dots, ax=axes[:, 0], location="left",
                 label="Elastic energy density")
    axes[-1, -1].plot(centres, np.gradient(centres, times))
    axes[-1, -1].set(xlabel="Centre of the disc", ylabel="Speed of the disc",
                     ylim=(0, None))
    plt.show()
