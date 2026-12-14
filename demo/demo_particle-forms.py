# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Sums over particles written in UFL (leopart.forms): a field carried by
# particles is projected onto a continuous space, where the particles
# leave part of the mesh empty. The particles carry the gradient of the
# field as well as its value, and the projection fits both.
#
# The cell by cell $l_2$ projection needs particles in every cell. Here
# the projection minimises, over a continuous space,
#
# $$
#   \sum_p m_p \left( (u(x_p) - \phi_p)^2
#     + \beta \lvert \nabla u(x_p) - g_p \rvert^2 \right)
#     + \int_\Omega \alpha h^2 \lvert \nabla u \rvert^2 \, \mathrm{d}x,
# $$
#
# where particle $p$ at $x_p$ carries the value $\phi_p$, the gradient
# $g_p$ and the mass $m_p$, and $h$ is the diameter of a cell. The last
# term, an ordinary integral over the mesh $\Omega$, decides the
# function where there are no particles. Its matrix is the sum of a
# matrix assembled from the particles and one assembled by DOLFINx. The
# field is known on the boundary of the mesh, where it is imposed as a
# boundary condition on both.

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart.cpp as pyleopart
import leopart.forms
import ufl


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


n = 32
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, n, n, cell_type=dolfinx.mesh.CellType.triangle)


def phi_f(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]) + x[0]


def grad_phi_f(x):
    return np.stack([
        np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]) + 1.0,
        np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])])


# Particles filling the mesh, except for a disc at its centre
xp, p2cell = pyleopart.mesh_fill(mesh._cpp_object, 15, seed=1)
outside = np.linalg.norm(xp - 0.5, axis=1) > 0.15
xp = np.c_[xp[outside], np.zeros(np.count_nonzero(outside))]
ptcls = pyleopart.Particles(mesh.comm, xp, p2cell[outside])
num_particles = mesh.comm.allreduce(xp.shape[0], op=MPI.SUM)
pprint(f"num particles: {xp.shape[0]}")

# Each particle carries the field, its gradient and a mass. With the
# masses summing to the area that the particles cover, a sum over the
# particles approximates the integral over it.
ptcls.add_field("phi", [1])
ptcls.add_field("grad_phi", [2])
ptcls.add_field("mass", [1])
ptcls.field("phi").data()[:, 0] = phi_f(ptcls.x().data().T)
ptcls.field("grad_phi").data()[:] = grad_phi_f(ptcls.x().data().T).T
ptcls.field("mass").data()[:] = (1.0 - np.pi * 0.15**2) / num_particles

# The measure of a sum over the particles, and the fields as
# coefficients that have a value at each particle
dp = leopart.forms.particle_measure(mesh, ptcls)
phi_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "phi")
g_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "grad_phi")
m_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "mass")

V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
alpha = dolfinx.fem.Constant(mesh, 1e-3)
h = ufl.CellDiameter(mesh)

# The weight of the gradients in the fit: the square of the cells'
# diameter, as a constant, a sum over particles having no geometric
# quantities but the coordinate
beta = dolfinx.fem.Constant(mesh, 2.0 / n**2)

# The particles' terms are compiled by LEoPart-x and the integral by
# DOLFINx. The gradients of the test and trial functions in a sum over
# particles are those at each particle.
a_p = leopart.forms.form(
    m_p * (u * v + beta * ufl.inner(ufl.grad(u), ufl.grad(v))) * dp)
L_p = leopart.forms.form(
    m_p * (phi_p * v + beta * ufl.inner(g_p, ufl.grad(v))) * dp)
a_dx = dolfinx.fem.form(
    alpha * h**2 * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)

# The field's values on the boundary
phi_exact = dolfinx.fem.Function(V)
phi_exact.interpolate(phi_f)
tdim = mesh.topology.dim
mesh.topology.create_connectivity(tdim - 1, tdim)
bc = dolfinx.fem.dirichletbc(phi_exact, dolfinx.fem.locate_dofs_topological(
    V, tdim - 1, dolfinx.mesh.exterior_facet_indices(mesh.topology)))

# Both matrices are assembled into one, without the rows and columns of
# the boundary's DoFs. Each sets their diagonal to one: in a PETSc
# matrix the diagonal is set and not added to, and the matrix is flushed
# before values are added to it again.
A = dolfinx.fem.petsc.create_matrix(a_dx)
dolfinx.fem.petsc.assemble_matrix(A, a_dx, [bc])
A.assemble(PETSc.Mat.AssemblyType.FLUSH)
leopart.forms.assemble_matrix(A, a_p, [bc])
A.assemble()

# The right-hand side is lifted for each matrix: what its left out
# columns multiply, the boundary values, is taken to the right
b = dolfinx.fem.petsc.create_vector(V)
with b.localForm() as b_local:
    b_local.set(0)
leopart.forms.assemble_vector(b, L_p)
dolfinx.fem.petsc.apply_lifting(b, [a_dx], [[bc]])
leopart.forms.apply_lifting(b, a_p, [bc])
b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
dolfinx.fem.petsc.set_bc(b, [bc])

phi = dolfinx.fem.Function(V)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")
ksp.solve(b, phi.x.petsc_vec)
phi.x.scatter_forward()

# A functional of the particles: the misfit of the projection and of
# its gradient, which are a function of the mesh and its gradient
# evaluated at the particles, both in one pass over them
e_p, grad_e_p = phi - phi_p, ufl.grad(phi) - g_p
misfit = mesh.comm.allreduce(leopart.forms.assemble_scalar(
    leopart.forms.form(
        m_p * (e_p**2 + ufl.inner(grad_e_p, grad_e_p)) * dp)),
    op=MPI.SUM) ** 0.5

l2_error = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(
    dolfinx.fem.form((phi - phi_exact)**2 * ufl.dx)), op=MPI.SUM) ** 0.5
h1_error = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(
    dolfinx.fem.form(ufl.inner(
        ufl.grad(phi - phi_exact), ufl.grad(phi - phi_exact)) * ufl.dx)),
    op=MPI.SUM) ** 0.5

# The coordinate in a sum over particles is the position of each
# particle: the particles' mass and their centre of mass, which is near
# the centre of the mesh, the disc being there
x = ufl.SpatialCoordinate(mesh)
mass = mesh.comm.allreduce(leopart.forms.assemble_scalar(
    leopart.forms.form(m_p * dp)), op=MPI.SUM)
centre = [mesh.comm.allreduce(leopart.forms.assemble_scalar(
    leopart.forms.form(m_p * x[i] * dp)), op=MPI.SUM) / mass
    for i in range(mesh.geometry.dim)]

pprint(f"Misfit at the particles: {misfit:.3e}", rank=0)
pprint(f"L2 error over the mesh:  {l2_error:.3e}", rank=0)
pprint(f"H1 error over the mesh:  {h1_error:.3e}", rank=0)
pprint(f"Mass of the particles:   {mass:.6f}", rank=0)
pprint("Centre of mass:          "
       + ", ".join(f"{c:.4f}" for c in centre), rank=0)

for obj in (ksp, b, A):
    obj.destroy()
