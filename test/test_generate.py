# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from helpers.containment import reference_coordinates, reference_distance

import dolfinx
import leopart

cell_types = [dolfinx.mesh.CellType.triangle,
              dolfinx.mesh.CellType.tetrahedron,
              dolfinx.mesh.CellType.quadrilateral,
              dolfinx.mesh.CellType.hexahedron]


def create_mesh(cell_type, dtype, n, comm=MPI.COMM_WORLD):
    mesh_fn = {
        2: dolfinx.mesh.create_unit_square,
        3: dolfinx.mesh.create_unit_cube
    }

    cell_dim = dolfinx.mesh.cell_dim(cell_type)
    return mesh_fn[cell_dim](comm, *[n] * cell_dim,
                             cell_type=cell_type, dtype=dtype)


def deform(mesh):
    """Move the mesh's nodes so that no cell is affine or a copy of
    another, keeping the boundary where it is."""
    x = mesh.geometry.x
    gdim = mesh.geometry.dim
    bump = np.prod(np.sin(np.pi * x[:, :gdim]), axis=1)
    for j in range(gdim):
        x[:, j] += 0.05 * bump * np.sin(3.0 * x[:, (j + 1) % gdim] + j)


def num_owned_cells(mesh):
    return mesh.topology.index_map(mesh.topology.dim).size_local


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_simple_mesh_fill(dtype, cell_type):
    num_p = 10
    mesh = create_mesh(cell_type, dtype, n=2)
    x, c = leopart.generation.mesh_fill(mesh, num_p)
    p = leopart.Particles(mesh.comm, x, c)
    assert p.x.array.shape[1] == mesh.geometry.dim
    assert np.all(p.x.array == x)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_points_are_in_their_cells(dtype, cell_type):
    mesh = create_mesh(cell_type, dtype, n=3)
    deform(mesh)
    num_p = 20
    x, c = leopart.generation.mesh_fill(mesh, num_p, seed=3)

    assert x.dtype == dtype
    assert c.dtype == np.int32
    assert x.shape == (num_p * num_owned_cells(mesh), mesh.geometry.dim)
    assert np.array_equal(c, np.repeat(np.arange(num_owned_cells(mesh)),
                                       num_p))
    # The pull-back here is of points rounded to the mesh's dtype
    assert np.all(reference_distance(mesh, c, x) <= 16 * np.finfo(dtype).eps)


@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_gives_every_cell_its_own_points(cell_type):
    mesh = create_mesh(cell_type, np.float64, n=3)
    num_p = 4
    x, c = leopart.generation.mesh_fill(mesh, num_p, seed=1)
    X = reference_coordinates(mesh, c, x).reshape(-1, num_p * x.shape[1])
    # No two cells have the same layout in reference coordinates
    assert np.unique(np.round(X, 8), axis=0).shape[0] == X.shape[0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_depends_on_the_seed_only(dtype, cell_type):
    mesh = create_mesh(cell_type, dtype, n=3)
    num_p = 5
    x, _ = leopart.generation.mesh_fill(mesh, num_p, seed=7)
    x_again, _ = leopart.generation.mesh_fill(mesh, num_p, seed=7)
    assert np.array_equal(x, x_again)

    if x.shape[0] > 0:
        x_other, _ = leopart.generation.mesh_fill(mesh, num_p, seed=8)
        assert not np.any(np.all(x == x_other, axis=1))
        x_unseeded, _ = leopart.generation.mesh_fill(mesh, num_p)
        assert not np.any(np.all(x == x_unseeded, axis=1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_of_chosen_cells(dtype, cell_type):
    """A cell's points are the first of its own sequence, whichever
    other cells are filled, in whatever order and with however many
    points, including none and more than a batch holds."""
    mesh = create_mesh(cell_type, dtype, n=3)
    deform(mesh)
    num_cells = num_owned_cells(mesh)
    max_p = 600
    x_all, _ = leopart.generation.mesh_fill(mesh, max_p, seed=5)
    x_all = x_all.reshape(num_cells, max_p, -1)

    rng = np.random.default_rng(seed=2)
    cells = rng.permutation(num_cells).astype(np.int32)[:(num_cells + 1) // 2]
    num_p = rng.choice([0, 1, 3, 40, max_p], cells.shape[0]).astype(np.int32)
    x, c = leopart.generation.mesh_fill(mesh, num_p, cells, seed=5)

    assert np.array_equal(c, np.repeat(cells, num_p))
    assert x.shape == (np.sum(num_p), mesh.geometry.dim)
    expected = np.concatenate(
        [x_all[cell, :n] for cell, n in zip(cells, num_p)]
        + [np.empty((0, mesh.geometry.dim), dtype=dtype)])
    # Basis values may depend on the batch they are tabulated in
    np.testing.assert_allclose(x, expected, rtol=0.0,
                               atol=100 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_does_not_depend_on_the_partition(dtype, cell_type):
    """Each process compares the points of its cells with those of the
    same cells of the same mesh held whole by one process."""
    num_p = 6
    mesh = create_mesh(cell_type, dtype, n=4)
    x, _ = leopart.generation.mesh_fill(mesh, num_p, seed=4)

    mesh_self = create_mesh(cell_type, dtype, n=4, comm=MPI.COMM_SELF)
    x_self, _ = leopart.generation.mesh_fill(mesh_self, num_p, seed=4)

    # Cells of the whole mesh by their index in the mesh as created
    original_self = mesh_self.topology.original_cell_index
    cell_self = np.empty_like(original_self)
    cell_self[original_self] = np.arange(original_self.shape[0])
    owned = mesh.topology.original_cell_index[:num_owned_cells(mesh)]

    x = x.reshape(owned.shape[0], num_p, -1)
    x_self = x_self.reshape(original_self.shape[0], num_p, -1)
    np.testing.assert_allclose(x, x_self[cell_self[owned]], rtol=0.0,
                               atol=100 * np.finfo(dtype).eps)


def test_mesh_fill_float32_points_are_float64_points_rounded():
    # Each process holds both meshes whole, so that their cells match
    cell_type = dolfinx.mesh.CellType.tetrahedron
    x = [leopart.generation.mesh_fill(
        create_mesh(cell_type, dtype, n=2, comm=MPI.COMM_SELF),
        10, seed=1)[0]
        for dtype in (np.float32, np.float64)]
    np.testing.assert_allclose(x[0], x[1], rtol=0.0,
                               atol=100 * np.finfo(np.float32).eps)


def create_submesh(mesh):
    """The submesh of the cells of the mesh, all but one in four of
    those owned, whose topology holds no original cell indices."""
    tdim = mesh.topology.dim
    cells = np.arange(num_owned_cells(mesh), dtype=np.int32)
    return dolfinx.mesh.create_submesh(mesh, tdim, cells[cells % 4 != 0])[0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_by_global_index(dtype, cell_type):
    mesh = create_mesh(cell_type, dtype, n=3)
    deform(mesh)
    num_p = 5
    key = leopart.generation.CellKey.global_index
    x, c = leopart.generation.mesh_fill(mesh, num_p, seed=3, key=key)
    assert np.all(reference_distance(mesh, c, x) <= 16 * np.finfo(dtype).eps)
    x_again, _ = leopart.generation.mesh_fill(mesh, num_p, seed=3, key=key)
    assert np.array_equal(x, x_again)

    # A cell's points are those of its global index, on a process that
    # owns the cell as on one that holds it as a ghost
    tdim = mesh.topology.dim
    imap = mesh.topology.index_map(tdim)
    cells = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    x, c = leopart.generation.mesh_fill(
        mesh, np.full_like(cells, num_p), cells, seed=3, key=key)
    X = reference_coordinates(mesh, c, x).reshape(cells.shape[0], -1)
    global_cells = imap.local_to_global(cells)
    all_cells = np.concatenate(mesh.comm.allgather(global_cells))
    all_X = np.concatenate(mesh.comm.allgather(X))
    order = np.argsort(all_cells, kind="stable")
    all_cells, all_X = all_cells[order], all_X[order]
    same_cell = all_cells[1:] == all_cells[:-1]
    np.testing.assert_allclose(all_X[1:][same_cell], all_X[:-1][same_cell],
                               rtol=0.0, atol=1e4 * np.finfo(dtype).eps)
    # No two cells have the same layout in reference coordinates
    first = np.concatenate([[True], ~same_cell])
    assert np.unique(np.round(all_X[first], 4), axis=0).shape[0] \
        == np.count_nonzero(first)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_mesh_fill_of_a_submesh(dtype, cell_type):
    mesh = create_mesh(cell_type, dtype, n=3)
    deform(mesh)
    submesh = create_submesh(mesh)
    num_p = 5
    with pytest.raises(RuntimeError, match="original indices"):
        leopart.generation.mesh_fill(submesh, num_p, seed=3)

    key = leopart.generation.CellKey.global_index
    x, c = leopart.generation.mesh_fill(submesh, num_p, seed=3, key=key)
    assert x.shape == (num_p * num_owned_cells(submesh), mesh.geometry.dim)
    assert np.all(reference_distance(submesh, c, x)
                  <= 16 * np.finfo(dtype).eps)
    x_again, _ = leopart.generation.mesh_fill(
        submesh, num_p, seed=3, key=key)
    assert np.array_equal(x, x_again)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_minimum_particles_per_cell_of_a_submesh(dtype):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, dtype, n=3)
    submesh = create_submesh(mesh)
    num_cells = num_owned_cells(submesh)
    num_p = 3
    ptcls = leopart.Particles(
        submesh.comm, np.empty((0, mesh.geometry.dim), dtype=dtype),
        np.empty(0, dtype=np.int32))
    with pytest.raises(RuntimeError, match="original indices"):
        leopart.balance.particles_per_cell(
            ptcls, submesh, num_p, num_p)
    leopart.balance.particles_per_cell(
        ptcls, submesh, num_p, num_p,
        key=leopart.generation.CellKey.global_index)
    assert ptcls.x.array.shape[0] == num_p * num_cells


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mesh_fill_of_no_cells_of_an_unsupported_cell_type_raises(dtype):
    mesh = dolfinx.mesh.create_unit_interval(MPI.COMM_WORLD, 4, dtype=dtype)
    none = np.empty(0, dtype=np.int32)
    with pytest.raises(RuntimeError, match="Unsupported cell type"):
        leopart.generation.mesh_fill(mesh, none, none, seed=1)


@pytest.mark.parametrize(("generate", "tdim"), [
    (leopart.generation.random_reference_triangle, 2),
    (leopart.generation.random_reference_tetrahedron, 3)])
def test_random_reference_simplex_is_uniform(generate, tdim):
    n = 200000
    X = generate(n, 1)
    assert X.shape == (n, tdim)
    assert np.array_equal(X, generate(n, 1))
    assert not np.array_equal(X, generate(n, 2))

    # Barycentric coordinates of points uniformly distributed in a
    # simplex are each in [0, 1], with mean 1 / (tdim + 1) and variance
    # tdim / ((tdim + 1)^2 (tdim + 2)), and any pair has the covariance
    # -1 / ((tdim + 1)^2 (tdim + 2)).
    lam = np.column_stack([1.0 - np.sum(X, axis=1), X])
    assert np.all(lam >= 0.0)
    assert np.all(lam <= 1.0)
    variance = tdim / ((tdim + 1)**2 * (tdim + 2))
    tol = 5.0 * np.sqrt(variance / n)
    assert np.all(np.abs(np.mean(lam, axis=0) - 1.0 / (tdim + 1)) < tol)
    cov = np.cov(lam.T)
    expected = (np.eye(tdim + 1) * (tdim + 1) - 1.0) \
        / ((tdim + 1)**2 * (tdim + 2))
    assert np.all(np.abs(cov - expected) < 5.0 * variance / np.sqrt(n))


def test_disc_fills_a_disc():
    centre, radius, spacing = (0.3, -0.2), 0.5, 0.02
    x, areas = leopart.generation.disc(centre, radius, spacing)
    r = np.linalg.norm(x - centre, axis=1)
    assert x.shape == (len(areas), 2)
    assert r.max() < radius
    assert r.max() > radius - spacing
    assert np.isclose(areas.sum(), np.pi * radius**2, rtol=1e-14)

    # The points are about the spacing apart, and stand for about its
    # square
    assert np.allclose(areas, spacing**2, rtol=0.1)

    # The centroid and the second moment of the areas are the disc's
    assert np.allclose(areas @ x / areas.sum(), centre, atol=1e-4)
    assert np.isclose(areas @ r**2, np.pi * radius**4 / 2, rtol=2e-3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_claim_from_global_points_gives_each_to_one_process(dtype, cell_type):
    mesh = create_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

    # The same points on every process: at random, at the nodes of the
    # mesh, which cells and processes share, and outside the mesh
    rng = np.random.default_rng(3)
    nodes = np.stack(np.meshgrid(
        *[np.linspace(0, 1, 5)] * gdim, indexing="ij"), -1).reshape(-1, gdim)
    inside = np.vstack([rng.random((200, gdim)), nodes])
    outside = 1.5 + rng.random((20, gdim))
    x = np.vstack([inside, outside]).astype(dtype)

    indices, cells = leopart.generation.claim_from_global_points(
        mesh, tree, x)
    assert indices.dtype == np.int32
    assert cells.dtype == np.int32
    assert len(indices) == len(cells)
    assert np.all(np.diff(indices) > 0)
    assert np.all((cells >= 0) & (cells < num_owned_cells(mesh)))

    # Each point inside the mesh is on one process, and none outside
    count = np.zeros(len(x), dtype=np.int64)
    count[indices] = 1
    count = mesh.comm.allreduce(count, op=MPI.SUM)
    assert np.all(count[:len(inside)] == 1)
    assert np.all(count[len(inside):] == 0)

    # In their cells, as relocation has it: relocating moves none
    p = leopart.Particles(mesh.comm, x[indices], cells)
    assert np.all(reference_distance(mesh, cells, x[indices]) <= 1e-5)
    p.relocate_bbox(mesh, tree, global_tree)
    assert p.num_particles == len(indices)
