# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart.cpp as pyleopart
import leopart.projection
import ufl

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]


def import_monolithic():
    """The reference solver, which needs PETSc in float64 with MUMPS"""
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")
    if not PETSc.Sys.hasExternalPackage("mumps"):
        pytest.skip("PETSc has no MUMPS")
    import monolithic
    return monolithic


def create_mesh(cell_type, n):
    """The square or cube [-1, 1]^d"""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    if tdim == 2:
        return dolfinx.mesh.create_rectangle(
            MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [n, n],
            cell_type=cell_type)
    return dolfinx.mesh.create_box(
        MPI.COMM_WORLD, [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], [n, n, n],
        cell_type=cell_type)


def swirl(mesh):
    """A velocity with no component normal to the boundary of
    [-1, 1]^d"""
    gdim = mesh.geometry.dim
    a = dolfinx.fem.Function(
        dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,))))

    def velocity(x):
        values = np.zeros((gdim, x.shape[1]))
        values[0] = x[1] * (1 - x[0] ** 2)
        values[1] = -x[0] * (1 - x[1] ** 2)
        return values

    a.interpolate(velocity)
    a.x.scatter_forward()
    return a


def create_particles(W, np_per_cell):
    """Particles filling W's mesh, with a scalar field "psi" """
    mesh = W.mesh
    x, c = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("psi", [1])
    return p


def create_spaces(mesh, k, kt):
    """The spaces of the projection, of the Lagrange multiplier and of
    the flux variable, and the entity map of the facets' mesh"""
    facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
    W = dolfinx.fem.functionspace(mesh, ("DG", k))
    T = dolfinx.fem.functionspace(mesh, ("DG", kt))
    Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", k))
    return W, T, Wbar, entity_map


def num_owned(V):
    return V.dofmap.index_map.size_local


def integral(f):
    form = dolfinx.fem.form(f * ufl.dx)
    return form.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form),
                                    op=MPI.SUM)


def polynomial(x, k):
    return 1 + x[0] - 0.5 * x[1] + (x[0] * x[1] if k > 1 else 0.0)


def test_cell_boundary_measure():
    # Each interior facet is integrated over from both of its cells
    mesh = create_mesh(CellType.triangle, 3)
    ds = leopart.projection.cell_boundary_measure(mesh)
    one = dolfinx.fem.Constant(mesh, 1.0)
    perimeter = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(one * ds)), op=MPI.SUM)
    h = 2 / 3
    assert perimeter == pytest.approx(18 * (2 + np.sqrt(2)) * h)

    # The normal points out of each cell: the divergence theorem
    x = ufl.SpatialCoordinate(mesh)
    flux = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(
        ufl.dot(x, ufl.FacetNormal(mesh)) * ds)), op=MPI.SUM)
    assert flux == pytest.approx(2 * 4.0)


@pytest.mark.parametrize("theta", [0.5, 1.0])
@pytest.mark.parametrize(("k", "kt"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("cell_type", cell_types)
def test_monolithic_reproduces_function_at_rest(cell_type, k, kt, theta):
    # Without advection, a continuous psi0 sampled by the particles is
    # its own projection: the multiplier is zero, and the flux variable
    # is psi0 on the facets
    monolithic = import_monolithic()
    mesh = create_mesh(cell_type, 2)
    W, T, Wbar, entity_map = create_spaces(mesh, k, kt)
    psi0 = dolfinx.fem.Function(W)
    psi0.interpolate(lambda x: polynomial(x, k))
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    p.field("psi").data()[:, 0] = polynomial(p.x().data().T, k)

    a = dolfinx.fem.Constant(mesh, np.zeros(mesh.geometry.dim))
    forms = leopart.projection.pde_projection_forms(
        W, T, Wbar, psi0, a, 0.1, theta, 1e-6)
    psi, lam, psibar = monolithic.solve(forms, entity_map, p, p.field("psi"))

    comm = mesh.comm
    n = num_owned(W)
    assert np.abs(psi.x.array[:n] - psi0.x.array[:n]).max(initial=0) < 1e-9
    assert comm.allreduce(np.abs(lam.x.array).max(initial=0),
                          op=MPI.MAX) < 1e-8
    expected = dolfinx.fem.Function(Wbar)
    expected.interpolate(lambda x: polynomial(x, k))
    n = num_owned(Wbar)
    assert np.abs(psibar.x.array[:n]
                  - expected.x.array[:n]).max(initial=0) < 1e-6


@pytest.mark.parametrize("theta", [0.5, 1.0])
@pytest.mark.parametrize(("k", "kt"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("cell_type", cell_types)
def test_monolithic_conserves_mass(cell_type, k, kt, theta):
    # Whatever the particles' data, the projection has the integral of
    # psi0 when nothing flows through the boundary
    monolithic = import_monolithic()
    mesh = create_mesh(cell_type, 2)
    W, T, Wbar, entity_map = create_spaces(mesh, k, kt)
    psi0 = dolfinx.fem.Function(W)
    psi0.interpolate(lambda x: 1 + np.sin(2 * x[0]) * np.cos(x[1]))
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    field = p.field("psi").data()
    field[:] = np.random.default_rng(7 + mesh.comm.rank).random(field.shape)

    forms = leopart.projection.pde_projection_forms(
        W, T, Wbar, psi0, swirl(mesh), 0.1, theta, 1e-6)
    psi, lam, _ = monolithic.solve(forms, entity_map, p, p.field("psi"))

    mass0 = integral(psi0)
    assert abs(mass0) > 1
    assert integral(psi) == pytest.approx(mass0, rel=1e-11)

    # The data are not those of psi0, so the constraint is active
    assert mesh.comm.allreduce(np.abs(lam.x.array).max(initial=0),
                               op=MPI.MAX) > 1e-3
