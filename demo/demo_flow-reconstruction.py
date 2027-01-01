# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# The flow in a closed box, reconstructed from a few noisy measurements
# of its velocity. The particles are the measurements: tracers seen at
# scattered points, as in particle tracking velocimetry, most cells of
# the mesh having none.
#
# Tracer $p$ at $x_p$ carries the velocity $d_p$, which is that of the
# flow there plus noise. The flow is slow, and driven by a force that is
# not known. So of all Stokes flows,
#
# $$
#   -\nabla^2 u + \nabla p = f, \qquad \nabla \cdot u = 0,
# $$
#
# at rest on the walls, the reconstruction is the one that minimises
#
# $$
#   \frac{1}{2 N} \sum_{p=1}^N \lvert u(x_p) - d_p \rvert^2
#   + \frac{\alpha}{2} \int_\Omega \lvert f \rvert^2 \, \mathrm{d}x,
# $$
#
# that is, the one that fits the tracers with the least force.
#
# A force that is a gradient changes the pressure and not the velocity,
# so the tracers say nothing about that part of it. What is left of any
# force is the curl of a function that is zero on the walls,
#
# $$
#   f = \nabla \times \psi =
#     \left( \frac{\partial \psi}{\partial y},
#            -\frac{\partial \psi}{\partial x} \right),
# $$
#
# and $\psi$ is the unknown. The pressure found is then that of the
# flow less the part that balances the gradient.

from mpi4py import MPI
from petsc4py import PETSc

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


# Triangles, each split in three at its centroid, on which the elements
# below give a velocity whose divergence vanishes at each point
n = 16
mesh = leopart.mesh.barycentric_split(dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, n, n))


def curl(s):
    return ufl.as_vector((s.dx(1), -s.dx(0)))


def integral(f):
    return mesh.comm.allreduce(dolfinx.fem.assemble_scalar(
        dolfinx.fem.form(f * ufl.dx)), op=MPI.SUM)


# ## The measurements
#
# The flow to be found, of a stream function $\phi$ which is flat enough
# at the walls for $\psi = -\nabla^2 \phi$ to be zero there. It is
# known in closed form, and so is not a solution on the mesh that the
# reconstruction could match exactly
x = ufl.SpatialCoordinate(mesh)
phi = (ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])) ** 3 * (
    ufl.cos(ufl.pi * x[0]) + 0.5 * ufl.cos(ufl.pi * x[1]))
u_exact = curl(phi)
f_exact = curl(-ufl.div(ufl.grad(phi)))

# Tracers at random points of the box, and the noise of each component
# of their velocities, of standard deviation `sigma`. The first process
# draws them, and each goes to the process that has its cell
num_tracers, sigma = 200, 0.1
points, noise = np.zeros((0, 2)), np.zeros((0, 2))
if mesh.comm.rank == 0:
    rng = np.random.default_rng(1)
    points = rng.random((num_tracers, 2))
    noise = sigma * rng.standard_normal((num_tracers, 2))
tracers = leopart.Particles.from_points(
    mesh, *leopart.relocate.create_relocation_trees(mesh), points,
    {"noise": noise})
d_property = tracers.add_property("d", [2])
d_property.interpolate(leopart.forms.expression(
    u_exact + leopart.forms.ParticleCoefficient(mesh, tracers, "noise"),
    tracers))

d_p = leopart.forms.ParticleCoefficient(mesh, tracers, "d")
dp = leopart.forms.particle_measure(mesh, tracers)

# ## The fit
#
# Both reconstructions below are the stationary point of a functional of
# a function $z$, one of whose components is the velocity $u$: the
# misfit, a sum over the tracers, plus integrals over the mesh. The
# functional is quadratic, so its second derivative is a matrix that
# does not depend on $z$, and one linear solve finds the point.
#
# The weight $\alpha$ says how closely to fit the tracers. Too small and
# the flow follows their noise, too large and it ignores them. It is
# chosen, without looking at the exact flow, so that the flow misses the
# tracers by as much as their noise does: a mean square misfit of
# $2 \sigma^2$, for two components.
alpha = dolfinx.fem.Constant(mesh, 1.0)


def fit(z, u, mesh_terms, bcs):
    """Set `z` to the stationary point of the misfit of `u` plus
    `mesh_terms`, with `alpha` such that the misfit is that of the noise"""
    e = u - d_p
    misfit = ufl.inner(e, e) / num_tracers * dp
    mean_square = leopart.forms.form(misfit)

    # The derivatives of the sum over the tracers are compiled by
    # LEoPart-x and those of the integrals by DOLFINx
    dJ_p = ufl.derivative(0.5 * misfit, z)
    a_p = leopart.forms.form(ufl.derivative(dJ_p, z))
    L_p = leopart.forms.form(-dJ_p)
    a_dx = dolfinx.fem.form(
        ufl.derivative(ufl.derivative(mesh_terms, z), z))

    # The right-hand side is minus the first derivative at $z = 0$, where
    # that of the integrals is zero
    z.x.array[:] = 0.0
    b = dolfinx.fem.Function(z.function_space)
    leopart.forms.assemble_vector(b.x.array, L_p)
    b.x.scatter_reverse(dolfinx.la.InsertMode.add)
    for bc in bcs:
        bc.set(b.x.array)

    A = dolfinx.fem.petsc.create_matrix(a_dx)
    ksp = PETSc.KSP().create(mesh.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")

    # The matrix is indefinite, and its factors take more memory than
    # MUMPS sets aside by default
    ksp.getPC().setFactorSetUpSolverType()
    ksp.getPC().getFactorMatrix().setMumpsIcntl(icntl=14, ival=200)
    ksp.setErrorIfNotConverged(True)

    def excess_misfit(log_alpha):
        alpha.value = 10.0**log_alpha
        A.zeroEntries()
        dolfinx.fem.petsc.assemble_matrix(A, a_dx, bcs)
        A.assemble(PETSc.Mat.AssemblyType.FLUSH)
        leopart.forms.assemble_matrix(A, a_p, bcs)
        A.assemble()
        ksp.solve(b.x.petsc_vec, z.x.petsc_vec)
        z.x.scatter_forward()
        value = mesh.comm.allreduce(
            leopart.forms.assemble_scalar(mean_square), op=MPI.SUM)
        return np.log(value / (2 * sigma**2))

    # The misfit grows with the weight. Come down from a large weight to
    # the decade that has the one sought: far below it, the factors take
    # much more memory
    log_alpha = 0
    while excess_misfit(log_alpha) > 0:
        log_alpha -= 1
    excess_misfit(scipy.optimize.brentq(
        excess_misfit, log_alpha, log_alpha + 1, xtol=1e-2))
    for obj in (ksp, A):
        obj.destroy()


tdim = mesh.topology.dim
mesh.topology.create_connectivity(tdim - 1, tdim)
walls = dolfinx.mesh.exterior_facet_indices(mesh.topology)


def zero_on_walls(V):
    """The boundary condition that a scalar component is zero"""
    return dolfinx.fem.dirichletbc(
        0.0, dolfinx.fem.locate_dofs_topological(V, tdim - 1, walls), V)


# ## The Stokes flow that fits the tracers
#
# The constraint that $u$ is the Stokes flow of the force is imposed by
# multipliers, a velocity $\lambda$ and a pressure $r$. The functional is
# the misfit plus
#
# $$
#   \int_\Omega \frac{\alpha}{2} \lvert \nabla \times \psi \rvert^2
#   + \nabla u : \nabla \lambda - p \, \nabla \cdot \lambda
#   - r \, \nabla \cdot u - (\nabla \times \psi) \cdot \lambda
#   \, \mathrm{d}x,
# $$
#
# and is stationary in all of $u$, $p$, $\psi$, $\lambda$ and $r$. Its
# derivative with respect to $u$ is the adjoint problem, a Stokes flow
# $\lambda$ driven by a point force at each tracer, of the tracer's
# misfit. The particles' mass matrix and load vector are those forces.
#
# The velocities are continuous and quadratic in each cell and the
# pressures linear and discontinuous, the Scott-Vogelius element.
cell = mesh.basix_cell()
P2 = basix.ufl.element("Lagrange", cell, 2, shape=(2,))
DG1 = basix.ufl.element("DG", cell, 1)
W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element(
    [P2, DG1, basix.ufl.element("Lagrange", cell, 2), P2, DG1]))
w = dolfinx.fem.Function(W)
u, p, psi, lmbda, r = ufl.split(w)

stokes_terms = (
    alpha / 2 * ufl.inner(curl(psi), curl(psi))
    + ufl.inner(ufl.grad(u), ufl.grad(lmbda))
    - p * ufl.div(lmbda) - r * ufl.div(u)
    - ufl.inner(curl(psi), lmbda)) * ufl.dx

# The velocity, its multiplier and $\psi$ are zero on the walls
bcs = [zero_on_walls(V) for V in (
    W.sub(0).sub(0), W.sub(0).sub(1), W.sub(2),
    W.sub(3).sub(0), W.sub(3).sub(1))]

# Each pressure is known up to a constant. One of its DoFs, in a cell of
# the first process, is set to zero to fix it
one_cell = np.arange(1 if mesh.comm.rank == 0 else 0, dtype=np.int32)
bcs += [dolfinx.fem.dirichletbc(
    0.0, dolfinx.fem.locate_dofs_topological(V, tdim, one_cell)[:1], V)
    for V in (W.sub(1), W.sub(4))]
fit(w, u, stokes_terms, bcs)
u_stokes, alpha_stokes = w.sub(0).collapse(), float(alpha.value)

# ## The smoothest velocity that fits the tracers
#
# For comparison, a fit that knows nothing of the flow but that it is at
# rest on the walls: the misfit plus $\alpha / 2 \int_\Omega \lvert
# \nabla u \rvert^2 \, \mathrm{d}x$. Without that term there is no
# answer where there are no tracers.
#
# In two dimensions this term does not bound a velocity at a point, so
# the fit gets worse as the mesh is refined. That of the Stokes flow
# settles: with 16, 32 and 64 squares along a side its error is 7.2%,
# 7.6% and 7.7%, against 25%, 29% and 33% here.
V = u_stokes.function_space
u_smooth = dolfinx.fem.Function(V)
fit(u_smooth, u_smooth,
    alpha / 2 * ufl.inner(ufl.grad(u_smooth), ufl.grad(u_smooth)) * ufl.dx,
    [zero_on_walls(V.sub(0)), zero_on_walls(V.sub(1))])
alpha_smooth = float(alpha.value)

# ## The errors


def relative_error(v, v_exact):
    e = v - v_exact
    return (integral(ufl.inner(e, e))
            / integral(ufl.inner(v_exact, v_exact))) ** 0.5


num_cells = mesh.topology.index_map(mesh.topology.dim).size_global
pprint(f"{num_tracers} tracers in a mesh of {num_cells} cells", rank=0)
for name, u_h, a in (("Smoothest velocity", u_smooth, alpha_smooth),
                     ("Stokes flow", u_stokes, alpha_stokes)):
    pprint(f"{name}: alpha = {a:.1e}, "
           f"error of the velocity {relative_error(u_h, u_exact):.1%}, "
           f"L2 norm of its divergence "
           f"{integral(ufl.div(u_h)**2) ** 0.5:.1e}", rank=0)
pprint(f"Error of the force: {relative_error(curl(psi), f_exact):.1%}",
       rank=0)

# Plot the speed of the flow, with the measurements, and of the two
# reconstructions
u_plot = dolfinx.fem.Function(V)
u_plot.interpolate(dolfinx.fem.Expression(
    u_exact, V.element.interpolation_points))
num_owned = V.dofmap.index_map.size_local
fields = [mesh.comm.gather(np.linalg.norm(
    u_h.x.array.reshape(-1, 2)[:num_owned], axis=1))
    for u_h in (u_plot, u_smooth, u_stokes)]
nodes = mesh.comm.gather(V.tabulate_dof_coordinates()[:num_owned, :2])
tracer_x = mesh.comm.gather(np.array(tracers.x.array))
tracer_d = mesh.comm.gather(np.array(d_property.array))
if mesh.comm.rank == 0:
    fields = [np.concatenate(field) for field in fields]
    levels = np.linspace(0, max(field.max() for field in fields), 21)
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4), layout="constrained", sharey=True)
    for ax, field, title in zip(axes, fields, (
            "Flow and measurements", "Smoothest velocity", "Stokes flow"),
            strict=True):
        contours = ax.tricontourf(*np.vstack(nodes).T, field, levels)
        ax.set(aspect="equal", xticks=[], yticks=[], title=title)
    axes[0].quiver(*np.vstack(tracer_x).T, *np.vstack(tracer_d).T,
                   color="white", width=0.004)
    fig.colorbar(contours, ax=axes, label="Speed", ticks=[0, 1, 2, 3])
    plt.show()
