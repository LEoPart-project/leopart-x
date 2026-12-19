# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# A proof of concept: the inviscid Burgers equation with the solution
# carried by particles, and no viscosity or limiter.
#
# In its material form, Du/Dt = 0, a particle that moves with u keeps
# its value, and in its conservative form,
#
#     u_t + (u^2 / 2)_x = 0,
#
# the integral of u over a cell changes by the fluxes through its
# facets. A time step uses both:
#
# 1. the particles move with the mesh's u_h, keeping their values;
# 2. the number of particles in each cell is bounded, new particles
#    taking u_h;
# 3. u_h is fitted to the particles by the PDE-constrained projection,
#    among the functions that satisfy the conservative form over the
#    step, with the flux u^2 / 2 linearised about the previous step.
#
# The particles carry the accuracy: their values are exact along the
# characteristics, and nothing changes them. u_h is constant on each
# cell (degree = 0), about the mean of the cell's particles, which a
# jump in their values cannot make overshoot as it does the slope of a
# fitted polynomial. At a shock, where particles of both states share
# cells, the constraint sets the integral of u_h over each cell, and so
# the speed of the shock.
#
# With degree = 1 the fit of the cells of the shock over- and
# undershoots by more than the jump, and the particles must be
# corrected for the scheme to be stable (correct_particles = True):
#
# 4. the particles are corrected by the difference between u_h and the
#    unconstrained fit of each cell to its particles.
#
# The initial condition is a hump, which steepens into a shock ahead of
# a rarefaction. u_h is compared with a first order finite volume
# solution on a finer grid.

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl

nx = 100
np_per_cell, np_min, np_max = 20, 10, 40
t_max = 0.5
cfl = 0.25
degree = 0
correct_particles = False

# The problem is in one dimension, and the mesh a strip of
# quadrilaterals, one cell high
h = 1.0 / nx
mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[0.0, 0.0], [1.0, h]], [nx, 1],
    cell_type=dolfinx.mesh.CellType.quadrilateral)
tdim = mesh.topology.dim
num_cells = mesh.topology.index_map(tdim).size_local


def u0(x):
    return np.where(np.abs(x - 0.3) < 0.2,
                    np.cos(np.pi * (x - 0.3) / 0.4)**2, 0.0)


def godunov(n, t_end):
    """The cell averages of the solution on n cells by Godunov's
    method, for u >= 0 that vanishes at both ends"""
    u = u0((np.arange(n) + 0.5) / n)
    t = 0.0
    while t < t_end - 1e-14:
        dt = min(0.4 / (n * u.max()), t_end - t)
        flux = 0.5 * u**2
        u[1:] -= dt * n * (flux[1:] - flux[:-1])
        t += dt
    return u


n_steps = int(np.ceil(t_max / (cfl * h)))
dt = t_max / n_steps

# The spaces of the projection, its Lagrange multiplier and its flux
# variable on the facets
facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
W = dolfinx.fem.functionspace(mesh, ("DG", degree))
T = dolfinx.fem.functionspace(mesh, ("DG", 0))
Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", degree))
u_h = dolfinx.fem.Function(W)
u_previous = dolfinx.fem.Function(W)
u_local = dolfinx.fem.Function(W)
correction = dolfinx.fem.Function(W)
lam = dolfinx.fem.Function(T)
ubar = dolfinx.fem.Function(Wbar)
ubar_previous = dolfinx.fem.Function(Wbar)

# The velocity (u_h, 0) that moves the particles
V = dolfinx.fem.functionspace(mesh, ("DG", degree, (2,)))
velocity = dolfinx.fem.Function(V)

xp, cells = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(mesh.comm, xp, cells)
ptcls.add_field("u", [1])
ptcls.field("u").data()[:, 0] = u0(ptcls.x().data()[:, 0])

tableau = leopart.advect.tableaus.order1.forward_euler()
tableau.check_and_create_fields(ptcls)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

leopart.transfer.transfer_to_function(u_h, ptcls, ptcls.field("u"))
u_h.x.scatter_forward()
ubar.interpolate(lambda x: u0(x[0]))

# The constraint of the projection is the conservative form with the
# flux (u_previous / 2) u. The flux through a facet is that of the flux
# variable, ubar_previous / 2 ubar, which is single-valued on the
# facet, so that the fluxes of the cells on its two sides cancel. The
# penalty beta, which holds the flux variable to u_h, is far greater
# than a given velocity needs, since here the flux variable is the
# velocity of the next step's flux.
beta = 0.1 / h
forms = leopart.projection.pde_projection_forms(
    W, T, Wbar, u_previous, ufl.as_vector((0.5 * u_previous, 0.0)), dt,
    theta=1.0, beta=beta)
forms = forms._replace(
    H=0.5 * ubar_previous * ufl.FacetNormal(mesh)[0]
    * ufl.TrialFunction(Wbar) * ufl.TestFunction(T)
    * leopart.projection.cell_boundary_measure(mesh))
condensation = leopart.projection.PDEStaticCondensation(
    dolfinx.fem.form(list(forms), entity_maps=[entity_map]), ptcls,
    ptcls.field("u"))

pattern = condensation.create_sparsity_pattern()
pattern.finalize()
A = dolfinx.cpp.la.petsc.create_matrix(mesh.comm, pattern)
b = dolfinx.fem.petsc.create_vector(Wbar)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")

integral_form = dolfinx.fem.form(u_h * ufl.dx)


def integral():
    return mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(integral_form), op=MPI.SUM)


integral0 = integral()
integral_change = 0.0
num_deleted, num_added, np_cell_max = 0, 0, 0
num_dofs = W.dofmap.index_map.size_local
u_h_range, up_range = (np.inf, -np.inf), (np.inf, -np.inf)
t = 0.0
for _ in range(n_steps):
    u_previous.x.array[:] = u_h.x.array
    ubar_previous.x.array[:] = ubar.x.array
    velocity.x.array[0::2] = u_h.x.array

    # 1. The characteristics
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: velocity, t, dt)
    t += dt

    # 2. Cells of the shock are cut down to np_max particles, and cells
    # of the rarefaction made up to np_min
    np_cell_max = max(np_cell_max, np.diff(ptcls.cell_offsets()).max())
    deleted, added = leopart.balance.particles_per_cell(
        ptcls, mesh, np_min, np_max, [("u", u_previous)])
    num_deleted += deleted
    num_added += added

    # 3. The constrained projection: assemble the system of the flux
    # variable, solve it, and recover u_h cell by cell
    A.zeroEntries()
    with b.localForm() as b_local:
        b_local.set(0)
    condensation.assemble(A, b)
    A.assemble()
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    ksp.solve(b, ubar.x.petsc_vec)
    ubar.x.scatter_forward()
    condensation.backsubstitute(ubar, u_h, lam)
    u_h.x.scatter_forward()

    # 4. The correction of the particles, after which the unconstrained
    # fit of each cell to its particles is u_h
    if correct_particles:
        leopart.transfer.transfer_to_function(
            u_local, ptcls, ptcls.field("u"))
        correction.x.array[:] = u_h.x.array - u_local.x.array
        leopart.transfer.accumulate_to_particles(
            ptcls, ptcls.field("u"), 1.0, 1.0, correction)

    up = ptcls.field("u").data()[:, 0]
    u_h_range = (min(u_h_range[0], u_h.x.array[:num_dofs].min()),
                 max(u_h_range[1], u_h.x.array[:num_dofs].max()))
    up_range = (min(up_range[0], up.min()), max(up_range[1], up.max()))
    integral_change = max(integral_change, abs(integral() - integral0))

# Gather the cells' midpoints, means of u_h and numbers of particles
cell_dofs = W.dofmap.list[:num_cells]
midpoints = dolfinx.mesh.compute_midpoints(
    mesh, tdim, np.arange(num_cells, dtype=np.int32))[:, 0]
gathered = mesh.comm.gather(
    (midpoints, u_h.x.array[cell_dofs].mean(axis=1),
     np.diff(ptcls.cell_offsets())[:num_cells]), root=0)
u_h_min = mesh.comm.allreduce(u_h_range[0], op=MPI.MIN)
u_h_max = mesh.comm.allreduce(u_h_range[1], op=MPI.MAX)
up_min = mesh.comm.allreduce(up_range[0], op=MPI.MIN)
up_max = mesh.comm.allreduce(up_range[1], op=MPI.MAX)
num_deleted = mesh.comm.allreduce(num_deleted, op=MPI.SUM)
num_added = mesh.comm.allreduce(num_added, op=MPI.SUM)
np_cell_max = mesh.comm.allreduce(np_cell_max, op=MPI.MAX)

if mesh.comm.rank == 0:
    x, u_mean, count = (np.concatenate(a) for a in zip(*gathered))
    order = np.argsort(x)
    x, u_mean, count = x[order], u_mean[order], count[order]
    refinement = 32
    u_ref = godunov(nx * refinement, t_max).reshape(nx, refinement).mean(
        axis=1)

    # The shock is the steepest fall of the cells' means
    x_shock = x[np.argmin(np.diff(u_mean))] + 0.5 * h
    x_shock_ref = x[np.argmin(np.diff(u_ref))] + 0.5 * h

    print(f"t = {t_max}, {nx} cells of width {h}, {n_steps} steps")
    print(f"shock at x = {x_shock:.3f} (reference: {x_shock_ref:.3f})")
    l1_error = h * np.abs(u_mean - u_ref).sum()
    print(f"L1 error of the cells' means {l1_error:.3e}")
    print(f"largest change of the integral of u_h {integral_change:.3e}")
    print(f"over all steps, with the initial condition in [0, 1]: u_h in "
          f"[{u_h_min:.3f}, {u_h_max:.3f}], particles' values in "
          f"[{up_min:.3f}, {up_max:.3f}]")
    print(f"particles in a cell before balancing: at most {np_cell_max}; "
          f"after: {count.min()} to {count.max()}")
    print(f"particles deleted: {num_deleted}, added: {num_added}, "
          f"now {count.sum()} of {nx * np_per_cell}")

for obj in (ksp, b, A):
    obj.destroy()
