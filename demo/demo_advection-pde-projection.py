# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Advection of a scalar field carried by particles, projected onto a
# discontinuous space at each time step in two ways:
#
# - by the PDE-constrained projection (leopart.projection), which
#   conserves the integral of the field to rounding;
# - by the local l_2 projection, which does not.
#
# The velocity turns the field about the centre of the square, and is
# reversed half way, so that the field returns to where it started.

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart.cpp as pyleopart
import leopart.projection
import ufl


def pprint(*msg, rank=None):
    if rank is not None and MPI.COMM_WORLD.rank != rank:
        return
    print(f"[{MPI.COMM_WORLD.rank}]: {' '.join(map(str, msg))}", flush=True)


mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)


def u_f(x):
    return np.stack((x[1] * (1 - x[0] ** 2), -x[0] * (1 - x[1] ** 2)))


def phi0_f(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])


def integral(f):
    return mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(f * ufl.dx)), op=MPI.SUM)


tableau = pyleopart.tableaus.order2.explicit_midpoint()
t_max = 2.0 * np.pi
n_steps = 40
dt = t_max / n_steps

# The velocity has no component normal to the boundary, so nothing
# flows through it
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (mesh.geometry.dim,)))
u = dolfinx.fem.Function(V)
u.interpolate(u_f)
u.x.scatter_forward()

# The spaces of the projection and of the Lagrange multiplier on the
# mesh, and of the flux variable on the mesh of the facets
k = 1
facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
W = dolfinx.fem.functionspace(mesh, ("DG", k))
T = dolfinx.fem.functionspace(mesh, ("DG", 0))
Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", k))

# Particles carrying the field, enough of them that no cell is left
# with too few for the local projection as they move
xp, p2cell = pyleopart.mesh_fill(mesh._cpp_object, 30, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = pyleopart.Particles(mesh.comm, xp, p2cell)
pprint(f"num particles: {xp.shape[0]}")
tableau.check_and_create_fields(ptcls)
phi0 = dolfinx.fem.Function(W)
phi0.interpolate(phi0_f)
ptcls.add_field("phi", [1])
pyleopart.transfer_to_particles(ptcls, ptcls.field("phi"), phi0._cpp_object)

# The constrained projection starts from the local projection
phi = dolfinx.fem.Function(W)
phi_previous = dolfinx.fem.Function(W)
lam = dolfinx.fem.Function(T)
phibar = dolfinx.fem.Function(Wbar)
phi_local = dolfinx.fem.Function(W)
pyleopart.transfer_to_function(phi._cpp_object, ptcls, ptcls.field("phi"))

# The forms of the constrained projection hold the velocity and the
# previous projection, which are read at each assembly
forms = leopart.projection.pde_projection_forms(
    W, T, Wbar, phi_previous, u, dt, theta=0.5, beta=1e-6)
condensation = leopart.projection.PDEStaticCondensation(
    dolfinx.fem.form(list(forms), entity_maps=[entity_map]), ptcls,
    ptcls.field("phi"))

# The system of the flux variable, which is all that is solved globally
pattern = condensation.create_sparsity_pattern()
pattern.finalize()
A = dolfinx.cpp.la.petsc.create_matrix(mesh.comm, pattern)
b = dolfinx.fem.petsc.create_vector(Wbar)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")

# Bounding-box trees for particles relocation cannot find by walking.
# The mesh does not change, so they are created once.
tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)

mass0 = integral(phi)
mass_change = 0.0
mass_change_local = 0.0
t = 0.0
for j in range(n_steps):
    t += dt
    pprint(f"Time step {j}, t = {t:.3e}", rank=0)
    if j == (n_steps // 2):
        pprint(f"Swap velocity direction at t = {t:.3e}", rank=0)
        u.x.array[:] *= -1
        u.x.scatter_forward()

    pyleopart.rk(mesh._cpp_object, tree, global_tree, ptcls, tableau,
                 lambda _t, u=u: u._cpp_object, t, dt)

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

    # The local projection of the same particles
    pyleopart.transfer_to_function(
        phi_local._cpp_object, ptcls, ptcls.field("phi"))

    mass_change = max(mass_change, abs(integral(phi) - mass0))
    mass_change_local = max(mass_change_local,
                            abs(integral(phi_local) - mass0))


def l2_error(f):
    return mesh.comm.allreduce(dolfinx.fem.assemble_scalar(
        dolfinx.fem.form((phi0 - f)**2 * ufl.dx)), op=MPI.SUM) ** 0.5


pprint("Largest change of the field's integral", rank=0)
pprint(f"  PDE-constrained projection: {mass_change:.3e}", rank=0)
pprint(f"  local l2 projection:        {mass_change_local:.3e}", rank=0)
pprint("L2 error at the final time", rank=0)
pprint(f"  PDE-constrained projection: {l2_error(phi):.3e}", rank=0)
pprint(f"  local l2 projection:        {l2_error(phi_local):.3e}", rank=0)

for obj in (ksp, b, A):
    obj.destroy()
