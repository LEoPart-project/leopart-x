# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import basix.ufl
import dolfinx
import leopart
import ufl

cell_types = [dolfinx.mesh.CellType.triangle,
              dolfinx.mesh.CellType.tetrahedron]


def create_mesh(cell_type, dtype, n):
    if cell_type == dolfinx.mesh.CellType.triangle:
        return dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, cell_type=cell_type, dtype=dtype)
    return dolfinx.mesh.create_unit_cube(
        MPI.COMM_WORLD, n, n, n, cell_type=cell_type, dtype=dtype)


def cell_volumes(mesh):
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local
    x = mesh.geometry.x[mesh.geometry.dofmaps[0][:num_cells]].astype(np.float64)
    edges = (x[:, 1:] - x[:, :1])[:, :, :mesh.geometry.dim]
    return np.abs(np.linalg.det(edges)) / (2 if tdim == 2 else 6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_barycentric_split(cell_type, dtype):
    mesh = create_mesh(cell_type, dtype, 4)

    # Cells that differ in shape and size
    x = mesh.geometry.x
    x[:, 0] += 0.05 * np.sin(np.pi * x[:, 0]) * np.sin(3.0 * x[:, 1])

    split = leopart.mesh.barycentric_split(mesh)
    tdim = mesh.topology.dim
    assert MPI.Comm.Compare(split.comm, mesh.comm) in {
        MPI.IDENT, MPI.CONGRUENT}
    assert split.geometry.x.dtype == dtype
    assert split.topology.cell_type == cell_type

    cell_map = mesh.topology.index_map(tdim)
    split_cell_map = split.topology.index_map(tdim)
    assert split_cell_map.size_global == (tdim + 1) * cell_map.size_global
    assert (split.geometry.index_map().size_global
            == mesh.geometry.index_map().size_global + cell_map.size_global)
    assert split_cell_map.num_ghosts > 0 or mesh.comm.size == 1

    # Each cell is split into pieces of equal volume
    comm = mesh.comm
    volumes = np.sort(np.concatenate(comm.allgather(cell_volumes(mesh))))
    split_volumes = np.sort(np.concatenate(
        comm.allgather(cell_volumes(split))))
    eps = np.finfo(dtype).eps
    assert np.allclose(split_volumes, np.repeat(volumes, tdim + 1) / (tdim + 1),
                       rtol=100 * eps, atol=0.0)

    # The pieces meet at their facets: the split mesh has the facets of
    # the mesh and, in each cell, one between each pair of its pieces
    mesh.topology.create_entities(tdim - 1)
    split.topology.create_entities(tdim - 1)
    assert (split.topology.index_map(tdim - 1).size_global
            == mesh.topology.index_map(tdim - 1).size_global
            + (tdim + 1) * tdim // 2 * cell_map.size_global)


def test_barycentric_split_partitioner():
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    split = leopart.mesh.barycentric_split(
        mesh, partitioner=dolfinx.mesh.create_cell_partitioner(
            dolfinx.mesh.GhostMode.none, 2))
    cell_map = split.topology.index_map(2)
    assert cell_map.num_ghosts == 0
    assert cell_map.size_global == 3 * mesh.topology.index_map(2).size_global


def test_barycentric_split_unsupported_cells():
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, 2, 2, cell_type=dolfinx.mesh.CellType.quadrilateral)
    with pytest.raises(ValueError, match="cells of type"):
        leopart.mesh.barycentric_split(mesh)

    num_cells = 1 if MPI.COMM_WORLD.rank == 0 else 0
    cells = np.array([[0, 1, 2]], dtype=np.int64)[:num_cells]
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                  [0.0, 1.0, 1.0]])[:3 * num_cells]
    element = basix.ufl.element("Lagrange", "triangle", 1, shape=(3,))
    surface = dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells, element, x)
    with pytest.raises(ValueError, match="cells of dimension"):
        leopart.mesh.barycentric_split(surface)

    cells = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64)[:num_cells]
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                  [0.5, 0.5], [0.0, 0.5], [0.5, 0.0]])[:6 * num_cells]
    element = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,))
    curved = dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells, element, x)
    with pytest.raises(ValueError, match="geometry of degree"):
        leopart.mesh.barycentric_split(curved)


@pytest.mark.parametrize("cell_type", cell_types)
def test_scott_vogelius_divergence_free(cell_type):
    pytest.importorskip("dolfinx.fem.petsc")
    from petsc4py import PETSc

    import dolfinx.fem.petsc

    if not PETSc.Sys.hasExternalPackage("mumps"):
        pytest.skip("Requires MUMPS")
    if PETSc.ScalarType != np.float64:
        pytest.skip("Requires PETSc with float64 scalars")

    mesh = leopart.mesh.barycentric_split(create_mesh(cell_type, np.float64, 2))
    tdim = mesh.topology.dim
    cell = mesh.basix_cell()
    W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([
        basix.ufl.element("Lagrange", cell, tdim, shape=(tdim,)),
        basix.ufl.element("DG", cell, tdim - 1)]))
    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)

    # A force that is not a gradient, and no flow through the boundary
    x = ufl.SpatialCoordinate(mesh)
    f = ufl.as_vector([ufl.sin(3.0 * x[(i + 1) % tdim]) for i in range(tdim)])
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) - p * ufl.div(v)
         - q * ufl.div(u)) * ufl.dx
    L = ufl.inner(f, v) * ufl.dx

    V, _ = W.sub(0).collapse()
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(
        (W.sub(0), V), tdim - 1, facets)
    bc = dolfinx.fem.dirichletbc(dolfinx.fem.Function(V), dofs, W.sub(0))

    # The pressure is known up to a constant, which is left to MUMPS
    problem = dolfinx.fem.petsc.LinearProblem(
        a, L, bcs=[bc], petsc_options_prefix="test_scott_vogelius_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps",
                       "mat_mumps_icntl_24": 1, "mat_mumps_icntl_25": 0})
    w_h = problem.solve()
    u_h = w_h.sub(0)

    def norm(expr):
        return np.sqrt(mesh.comm.allreduce(dolfinx.fem.assemble_scalar(
            dolfinx.fem.form(ufl.inner(expr, expr) * ufl.dx))))

    assert norm(u_h) > 1e-4
    assert norm(ufl.div(u_h)) < 1e-10 * norm(ufl.grad(u_h))
