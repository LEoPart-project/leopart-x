# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Advection of a scalar field carried by particles, and its projection
# onto a function of the mesh that conserves the integral of the field,
# using `leopart.projection`.
#
# The particles carry a field that is initially a smooth bump. They
# move with a velocity that turns them about the centre of the square,
# and that is reversed half way, so that they return to where they
# started. At each time step the field is projected onto a
# discontinuous space in two ways:
#
# - by the local $l_2$ projection (see
#   `demo_advection-l2-projection.py`), which fits the particles of
#   each cell and nothing else, so the integral of the projection
#   changes as particles move from cell to cell;
# - by the PDE-constrained projection, the function $\phi$ that fits
#   the particles in the same least-squares sense among those that
#   satisfy a conservation law: over a time step $\Delta t$ from the
#   previous projection $\phi^0$, in each cell $K$,
#
#   $$
#     \int_K \frac{\phi - \phi^0}{\Delta t} \, dx
#     + \int_{\partial K} u \cdot n \, \bar{\phi} \, ds = 0.
#   $$
#
#   Here $u$ is the velocity, $n$ the outward normal and $\bar{\phi}$ a
#   flux variable on the facets, with one value on a facet for the
#   cells on its two sides. What leaves a cell enters its neighbour,
#   and with no flow through the boundary the integral of $\phi$ over
#   the domain does not change.
#
# A Lagrange multiplier, constant in each cell, enforces the
# constraint. The projection and the multiplier couple the DoFs of one
# cell only, so they are eliminated cell by cell (static condensation),
# which leaves a global system for the flux variable alone.

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl


def pprint(*msg):
    if MPI.COMM_WORLD.rank == 0:
        print(*msg, flush=True)


mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)


def u_f(x):
    return np.stack((x[1] * (1 - x[0] ** 2), -x[0] * (1 - x[1] ** 2)))


def phi0_f(x):
    return np.exp(-((x[0] - 0.4) ** 2 + x[1] ** 2) / 0.1)


# The velocity, a function of the mesh
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (mesh.geometry.dim,)))
u = dolfinx.fem.Function(V)
u.interpolate(u_f)
u.x.scatter_forward()

# 30 particles are generated at random positions in each cell
xp, p2cell = leopart.generation.mesh_fill(mesh, 30, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(mesh.comm, xp, p2cell)
pprint("Number of particles:",
       mesh.comm.allreduce(xp.shape[0], op=MPI.SUM))

# The field, with a value for each particle, set from the particles'
# positions
ptcls.add_field("phi", [1])
ptcls.field("phi").data()[:, 0] = phi0_f(ptcls.x().data().T)

# The spaces of the projection and of the Lagrange multiplier on the
# mesh, and of the flux variable on the mesh of the facets
facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
W = dolfinx.fem.functionspace(mesh, ("DG", 1))
T = dolfinx.fem.functionspace(mesh, ("DG", 0))
Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", 1))

phi = dolfinx.fem.Function(W)
phi_previous = dolfinx.fem.Function(W)
lam = dolfinx.fem.Function(T)
phibar = dolfinx.fem.Function(Wbar)
phi_local = dolfinx.fem.Function(W)

# The time step, which the constraint holds
t_max = 2.0 * np.pi
n_steps = 40
dt = t_max / n_steps

# The forms of the constrained projection. They hold the velocity and
# the previous projection, which are read at each assembly. A small
# penalty beta ties the flux variable to the projection on the facets,
# and theta weights a term that vanishes with a piecewise constant
# multiplier.
forms = leopart.projection.pde_projection_forms(
    W, T, Wbar, phi_previous, u, dt, theta=0.5, beta=1e-6)
condensation = leopart.projection.PDEStaticCondensation(
    dolfinx.fem.form(list(forms), entity_maps=[entity_map]), ptcls,
    ptcls.field("phi"))

# The system of the flux variable and its solver
A = condensation.create_matrix_petsc()
b = dolfinx.fem.petsc.create_vector(Wbar)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")


def project():
    # The constrained projection: assemble the system of the flux
    # variable, solve it, and recover the projection cell by cell
    phi_previous.x.array[:] = phi.x.array
    A.zeroEntries()
    with b.localForm() as b_local:
        b_local.set(0)
    condensation.assemble(A, b)
    A.assemble()
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    ksp.solve(b, phibar.x.petsc_vec)
    phibar.x.scatter_forward()
    condensation.backsubstitute(phibar, phi, lam)

    # The local projection of the same particles (used here only for comparison)
    leopart.transfer.transfer_to_function(
        phi_local, ptcls, ptcls.field("phi"))


def integral(f):
    return mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(f * ufl.dx)), op=MPI.SUM)


# The constrained projection starts from the initial field on the mesh,
# and conserves its integral
phi0 = dolfinx.fem.Function(W)
phi0.interpolate(phi0_f)
phi.x.array[:] = phi0.x.array
mass0 = integral(phi)

# The time stepping scheme
tableau = leopart.advect.tableaus.order2.explicit_midpoint()
tableau.check_and_create_fields(ptcls)

# Bounding-box trees for particles the relocation algorithm cannot find
# by traversing neighbouring cells.
# The mesh does not change, so they are created once.
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

mass_change = 0.0
mass_change_local = 0.0
t = 0.0
for j in range(n_steps):
    t += dt
    if j == n_steps // 2:
        pprint(f"Reverse the velocity after step {j}")
        u.x.array[:] *= -1
        u.x.scatter_forward()

    # Move the particles. The velocity is given as a function of time.
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: u, t, dt)
    project()

    mass_change = max(mass_change, abs(integral(phi) - mass0))
    mass_change_local = max(mass_change_local,
                            abs(integral(phi_local) - mass0))


# The particles are back where they started, up to the error of the
# time stepping, so the projections are compared with the initial field
def l2_error(f):
    return integral((f - phi0) ** 2) ** 0.5


pprint("Largest relative change of the field's integral")
pprint(f"  PDE-constrained projection: {mass_change / mass0:.3e}")
pprint(f"  local l2 projection:        {mass_change_local / mass0:.3e}")
pprint("L2 error at the final time")
pprint(f"  PDE-constrained projection: {l2_error(phi):.3e}")
pprint(f"  local l2 projection:        {l2_error(phi_local):.3e}")

for obj in (ksp, b, A):
    obj.destroy()
