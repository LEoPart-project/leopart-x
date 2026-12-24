# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Two elastic discs collide off-centre, deform, turn and rebound, by the
# material point method.
#
# The particles are the solid: each is a piece of it, of volume $V_p$ at
# rest, that carries its position $x_p$, its velocity $v_p$ and its
# deformation gradient $F_p$ as it moves from cell to cell. The mesh
# fills the box that the discs move in, and holds nothing of its own.
# At each stage of each time step
#
# 1. the mesh takes its velocity $v_h$ and its acceleration $a_h$ from
#    the particles, where they are now,
# 2. the particles take their rates of change from the mesh, and
# 3. the particles move, and carry what they hold with them.
#
# There is no contact algorithm. The discs interact because they move in
# one velocity field, which is continuous over the mesh, so they meet
# when they are about a cell apart and do not slide over each other.

from mpi4py import MPI

import matplotlib.pyplot as plt
import numpy as np

import dolfinx
import leopart
import ufl
from leopart.forms import ParticleCoefficient, expression, form


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


n = 40
h = 1.0 / n
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, n, n, cell_type=dolfinx.mesh.CellType.quadrilateral)
num_cells = mesh.topology.index_map(mesh.topology.dim).size_local

# The particles of a disc lie on rings about its centre, so that its
# surface is a circle. The rings are a quarter of a cell apart, as are
# the particles around each ring, and each ring is turned from the one
# inside it. The volume $V_p$ at rest of a particle's piece of the disc
# is its share of the area between its ring's two edges.
radius = 0.18
num_rings = round(radius / (0.25 * h))
ring_width = radius / num_rings


def disc(centre):
    points, volumes = [], []
    for i in range(num_rings):
        r = (i + 0.5) * ring_width
        num_points = round(2 * np.pi * r / ring_width)
        angle = i + 2 * np.pi * np.arange(num_points) / num_points
        points.append(centre + r * np.c_[np.cos(angle), np.sin(angle)])
        volumes.append(
            np.full(num_points, 2 * np.pi * r * ring_width / num_points))
    return np.vstack(points), np.concatenate(volumes)


# The first process creates all of the particles, in any one of its
# cells, with the volume and the velocity of each. The discs move
# towards each other. Relocation then finds each particle's cell and
# sends it to the process that owns the cell.
xp, volumes, velocities = np.zeros((0, 3)), np.zeros(0), np.zeros((0, 2))
if mesh.comm.rank == 0:
    discs = [disc(centre) for centre in ([0.28, 0.44], [0.72, 0.56])]
    xp = np.zeros((sum(len(volume) for _, volume in discs), 3))
    xp[:, :2] = np.vstack([points for points, _ in discs])
    volumes = np.concatenate([volume for _, volume in discs])
    velocities = np.zeros((len(xp), 2))
    velocities[:, 0] = np.where(xp[:, 0] < 0.5, 0.25, -0.25)
ptcls = leopart.Particles(
    mesh.comm, xp, np.zeros(len(xp), dtype=np.int32))
volume_property = ptcls.add_property("volume", ())
v_property = ptcls.add_property("v", [2])
volume_property.array[:] = volumes
v_property.array[:] = velocities
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
ptcls.relocate_bbox(mesh, tree, global_tree)
pprint(f"num particles: {ptcls.num_particles}")

# The deformation gradient and the stress of each particle. The discs
# start undeformed.
F_property = ptcls.add_property("F", [2, 2])
sigma_property = ptcls.add_property("sigma", [2, 2])
shear_property = ptcls.add_property("shear", ())
F_property.array[:] = np.eye(2)

# The density and the elastic parameters
rho, E, nu = 1000.0, 1000.0, 0.3
mu, lmbda = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))

# The particles' properties as coefficients of forms, and the measure
# of a sum over the particles
dp = leopart.forms.particle_measure(mesh, ptcls)
v_p = ParticleCoefficient(mesh, ptcls, "v")
volume = ParticleCoefficient(mesh, ptcls, "volume")
F_p = ParticleCoefficient(mesh, ptcls, "F")
x = ufl.SpatialCoordinate(mesh)

# UFL differentiates the energy density $\psi$ of a neo-Hookean solid
# at each particle, for the Kirchhoff stress $\tau = (\partial \psi /
# \partial F) F^T$ and the Cauchy stress $\sigma = \tau / J$, where $J
# = \det F$ is the particle's volume now over its volume at rest
F = ufl.variable(F_p)
J = ufl.det(F)
psi = (mu / 2 * (ufl.tr(F.T * F) - 2 - 2 * ufl.ln(J))
       + lmbda / 2 * ufl.ln(J) ** 2)
tau = ufl.diff(psi, F) * F_p.T
new_sigma = expression(tau / J, ptcls)

# ## From the particles to the mesh
#
# The velocity $v_h$ and the acceleration $a_h$ of the mesh are
# continuous and bilinear in each cell. Their mass is that of the
# particles, lumped at the nodes: the mass of each particle goes to the
# nodes of its cell in the proportions of their basis functions, as
# does its momentum.
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
v = ufl.TestFunction(V)
v_h, a_h = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
m_h = dolfinx.fem.Function(V)
mass = form(rho * volume * (v[0] + v[1]) * dp)
momentum = form(rho * volume * ufl.inner(v_p, v) * dp)

# The force on the nodes is
#
# $$
#   f(v) = -\int_\Omega \sigma : \nabla v \, \mathrm{d}x,
# $$
#
# over the discs $\Omega$ as they are now. As a sum over the particles
# it is
#
# $$
#   -\sum_p V_p \, \tau(F_p) : \nabla v(x_p),
# $$
#
# which conserves energy but does not converge as the mesh is refined:
# the gradient of $v$ is discontinuous from cell to cell, each
# particle's piece of a disc counts wholly in the cell of the particle,
# also where it lies across two cells, and the error of the sum grows
# with the number of cells.
#
# A cell that is full of the solid needs no sum: there the force is the
# integral over the cell of $\sigma_h : \nabla v$, in which $\sigma_h$
# is the $l_2$ projection onto the cell of the particles' stresses
# $\sigma(F_p)$. The sum is kept for the cells at the surface of a disc,
# which the solid fills in part, and which are few.
S = dolfinx.fem.functionspace(mesh, ("DG", 1, (2, 2)))
sigma_h = dolfinx.fem.Function(S)
DG0 = dolfinx.fem.functionspace(mesh, ("DG", 0))
full_h = dolfinx.fem.Function(DG0)
force_full = dolfinx.fem.form(
    -full_h * ufl.inner(sigma_h, ufl.grad(v)) * ufl.dx)
force_surface = form(
    -volume * (1 - full_h) * ufl.inner(tau, ufl.grad(v)) * dp)

# A cell is full where the solid fills the surroundings of each of its
# nodes: the volume of the particles now, shared among the nodes as
# their mass is, is all but a twentieth of the volume that belongs to
# the node. Between two discs the nodes fill only as the gap closes.
Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
q = ufl.TestFunction(Q)
fill_h = dolfinx.fem.Function(Q)
particle_volume = form(volume * ufl.det(F_p) * q * dp)
node_volume = dolfinx.fem.Function(Q)
dolfinx.fem.assemble_vector(node_volume.x.array, dolfinx.fem.form(q * ufl.dx))
node_volume.x.scatter_reverse(dolfinx.la.InsertMode.add)
node_volume.x.scatter_forward()
full_fraction = 0.95
cell_nodes = Q.dofmap.list[:num_cells]
cell_dof = DG0.dofmap.list[:num_cells, 0]


def assemble(f, *assemblies):
    # A function of the mesh from sums over the particles and integrals
    # over the cells of this process and of its neighbours
    f.x.array[:] = 0.0
    for assemble_vector, L in assemblies:
        assemble_vector(f.x.array, L)
    f.x.scatter_reverse(dolfinx.la.InsertMode.add)
    f.x.scatter_forward()


# ## From the mesh to the particles
#
# The particles move with the mesh, accelerate with it and deform by
# its gradient,
#
# $$
#   \frac{\mathrm{d} x_p}{\mathrm{d} t} = v_h(x_p), \qquad
#   \frac{\mathrm{d} v_p}{\mathrm{d} t} = a_h(x_p), \qquad
#   \frac{\mathrm{d} F_p}{\mathrm{d} t} = \nabla v_h(x_p) \, F_p.
# $$
#
# Positions have three components, whatever the dimension of the mesh.
rates = {"x": expression(ufl.as_vector([v_h[0], v_h[1], 0.0]), ptcls),
         "v": expression(a_h, ptcls),
         "F": expression(ufl.grad(v_h) * F_p, ptcls)}
shapes = {"x": [3], "v": [2], "F": [2, 2]}


def values(name):
    # The position, the velocity or the deformation gradient of the
    # particles now
    return ptcls.x.array if name == "x" else ptcls.property(name).array


# ## In time
#
# The fourth order Runge-Kutta method, by its Butcher tableau,
# integrates the particles' positions, velocities and deformation
# gradients. A method of first order does not serve: with particles
# crossing from cell to cell, its error feeds energy to the discs.
tableau = leopart.advect.tableaus.order4.classic()
num_stages = len(tableau.b)

# For each of the position, the velocity and the deformation gradient,
# the particles hold its value at the start of a time step and its rate
# of change at each stage
start = {name: ptcls.add_property(f"{name}_start", shape)
         for name, shape in shapes.items()}
stage_rates = {name: [ptcls.add_property(f"{name}_rate_{i}", shape)
                      for i in range(num_stages)]
               for name, shape in shapes.items()}

# The time step is a fifth of the time that a wave of speed $(E /
# \rho)^{1/2}$ takes to cross a cell
t_max = 1.2
n_steps = round(t_max / (0.2 * h / (E / rho) ** 0.5))
dt = t_max / n_steps


def compute_rates(stage):
    # The mass and the velocity of the mesh, where there are particles
    assemble(m_h, (leopart.forms.assemble_vector, mass))
    m_h.x.array[m_h.x.array <= 0.0] = 1.0
    assemble(v_h, (leopart.forms.assemble_vector, momentum))
    v_h.x.array[:] /= m_h.x.array

    # The cells that are full of the solid, and the stress in them
    assemble(fill_h, (leopart.forms.assemble_vector, particle_volume))
    full = (fill_h.x.array[cell_nodes]
            >= full_fraction * node_volume.x.array[cell_nodes]).all(axis=1)
    full_h.x.array[cell_dof] = full
    sigma_property.interpolate(new_sigma)
    leopart.transfer.transfer_to_function(
        sigma_h, ptcls, sigma_property,
        np.flatnonzero(full).astype(np.int32))

    # The acceleration of the mesh
    assemble(a_h, (dolfinx.fem.assemble_vector, force_full),
             (leopart.forms.assemble_vector, force_surface))
    a_h.x.array[:] /= m_h.x.array

    # The rates of change of the particles, from the mesh
    for name, rate in rates.items():
        stage_rates[name][stage].interpolate(rate)


def set_state(weights):
    # Each of the position, the velocity and the deformation gradient
    # is its value at the start of the time step and the time step
    # times a weighted sum of its rates of change at the stages. The
    # particles then carry their properties from cell to cell and from
    # process to process.
    for name in rates:
        values(name)[:] = start[name].array + dt * sum(
            weight * rate.array
            for weight, rate in zip(weights, stage_rates[name]))
    ptcls.relocate(mesh, tree, global_tree)


# The norm of the deviatoric part of the Cauchy stress in the plane, to
# plot
s = ufl.dev(tau / J)
shear_stress = expression(ufl.sqrt(ufl.inner(s, s)), ptcls)

# The energies and momenta of the discs, which the collision conserves
kinetic = form(rho * volume / 2 * ufl.inner(v_p, v_p) * dp)
elastic = form(volume * psi * dp)
momentum_x = form(rho * volume * v_p[0] * dp)
angular = form(rho * volume * (x[0] * v_p[1] - x[1] * v_p[0]) * dp)


def total(M):
    return mesh.comm.allreduce(leopart.forms.assemble_scalar(M), op=MPI.SUM)


def snapshot(t):
    shear_property.interpolate(shear_stress)
    data = mesh.comm.gather(np.c_[
        ptcls.x.array[:, :2], shear_property.array])
    if mesh.comm.rank == 0:
        snapshots.append((t, np.vstack(data)))


snapshots = []
snapshot(0.0)
history = [[total(M) for M in (kinetic, elastic, momentum_x, angular)]]
for j in range(1, n_steps + 1):
    for name in rates:
        start[name].array[:] = values(name)

    # Each stage starts from the rates of change of the stages before
    # it, and the time step ends with those of all of them
    for i in range(num_stages):
        set_state(tableau.a[i, :i])
        compute_rates(i)
    set_state(tableau.b)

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

# Plot the particles coloured by the deviatoric stress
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
