# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# The change of the integral of a field carried by particles, projected
# at each time step by the local projection and by the PDE-constrained
# projection. The problem is that of demo_advection-pde-projection.py.
#
# Run in serial:
#   python3 conservation.py

from mpi4py import MPI
from petsc4py import PETSc

import common
import matplotlib.pyplot as plt
import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl

mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [32, 32],
    cell_type=dolfinx.mesh.CellType.triangle)


def phi0_f(x):
    return np.exp(-((x[0] - 0.4) ** 2 + x[1] ** 2) / 0.1)


V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
u = dolfinx.fem.Function(V)
u.interpolate(common.u_f)

xp, p2cell = leopart.generation.mesh_fill(mesh, 30, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(mesh.comm, xp, p2cell)
phi_p = ptcls.add_field("phi", ())
phi_p.interpolate(phi0_f)

facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
W = dolfinx.fem.functionspace(mesh, ("DG", 1))
T = dolfinx.fem.functionspace(mesh, ("DG", 0))
Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", 1))

phi = dolfinx.fem.Function(W)
phi_previous = dolfinx.fem.Function(W)
lam = dolfinx.fem.Function(T)
phibar = dolfinx.fem.Function(Wbar)
phi_local = dolfinx.fem.Function(W)

n_steps = 80
dt = 2.0 * np.pi / n_steps

forms = leopart.projection.pde_projection_forms(
    W, T, Wbar, phi_previous, u, dt, theta=0.5, beta=1e-6)
condensation = leopart.projection.PDEStaticCondensation(
    dolfinx.fem.form(list(forms), entity_maps=[entity_map]), ptcls, phi_p)

A = condensation.create_matrix_petsc()
b = dolfinx.fem.petsc.create_vector(Wbar)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")


def project():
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
    leopart.transfer.transfer_to_function(phi_local, ptcls, phi_p)


def integral(f):
    return dolfinx.fem.assemble_scalar(dolfinx.fem.form(f * ufl.dx))


phi.interpolate(phi0_f)
mass0 = integral(phi)

tableau = leopart.advect.tableaus.order2.explicit_midpoint()
tableau.check_and_create_fields(ptcls)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

times, change, change_local = [], [], []
t = 0.0
for j in range(n_steps):
    t += dt
    if j == n_steps // 2:
        u.x.array[:] *= -1
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: u, t, dt)
    project()
    times.append(t)
    change.append(abs(integral(phi) - mass0) / mass0)
    change_local.append(abs(integral(phi_local) - mass0) / mass0)

print(f"largest change: constrained {max(change):.3e}, "
      f"local {max(change_local):.3e}")

# A change of exactly zero is drawn at the precision of the arithmetic
floor = np.finfo(float).eps / 2
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
ax.semilogy(times, np.maximum(change_local, floor), color=common.colours[1],
            lw=1.6, label="least squares")
ax.semilogy(times, np.maximum(change, floor), color=common.colours[0],
            lw=1.6, label="PDE-constrained")
ax.set_xlim(0.0, times[-1])
ax.set_ylim(1e-17, 1e-1)
ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4])
ax.minorticks_off()
ax.set_xticks([])
ax.set_xlabel("time")
ax.set_ylabel("relative change of mass")
ax.grid(axis="y", color=common.grid, lw=0.6)
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="center right")
fig.tight_layout()
fig.savefig(common.out_dir / "conservation.png")

for obj in (ksp, b, A):
    obj.destroy()
