# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Relocation stopping particles at exterior facets (stop_facets)"""

from mpi4py import MPI

import numpy as np
import pytest
from containment import containment_tol, reference_distance

import dolfinx
import leopart.cpp as pyleopart

CELL_TYPES = [dolfinx.mesh.CellType.triangle,
              dolfinx.mesh.CellType.quadrilateral,
              dolfinx.mesh.CellType.tetrahedron,
              dolfinx.mesh.CellType.hexahedron]


def create_box(cell_type, dtype, n):
    """A unit box with n cells in each direction, with ghost cells"""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    if tdim == 2:
        return dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, cell_type=cell_type, dtype=dtype)
    return dolfinx.mesh.create_unit_cube(
        MPI.COMM_WORLD, n, n, n, cell_type=cell_type, dtype=dtype)


def boundary_facets(mesh, marker=None):
    """The exterior facets whose vertices all satisfy the marker, every
    one by default, as relocate takes them: sorted, int32"""
    if marker is None:
        def marker(x):
            return np.full(x.shape[1], True)
    facets = dolfinx.mesh.locate_entities_boundary(
        mesh, mesh.topology.dim - 1, marker)
    return np.sort(facets).astype(np.int32)


def particles_in_their_cells(mesh, ptcls):
    cells = np.asarray(ptcls.particle_to_cell(), dtype=np.int32)
    dist = reference_distance(mesh, cells, ptcls.x().data())
    return np.all(dist <= containment_tol(mesh))


def all_ranks(comm, local_ok):
    return comm.allreduce(bool(local_ok), op=MPI.LAND)


def by_id(comm, ptcls, values):
    """Global IDs of every particle on every process, sorted, and the
    values of each in that order"""
    ids = np.concatenate(comm.allgather(np.asarray(ptcls.global_ids())))
    values = np.concatenate(comm.allgather(np.asarray(values)))
    order = np.argsort(ids)
    return ids[order], values[order]


def create_particles(mesh, np_per_cell=5):
    """Particles filling the mesh, with their global IDs in a field"""
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    ptcls.add_field("id", [1], np.int64)
    ptcls.field("id").data()[:, 0] = np.asarray(ptcls.global_ids())
    return ptcls


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_stops_particles_at_the_boundary(cell_type, dtype):
    # Every particle moves by a cell and a half in x and less in the
    # other directions, so many leave the mesh, some beyond an edge or a
    # corner, and some after crossing to another process. With every
    # exterior facet a stop facet none is deleted: a particle that left
    # is on the boundary, in its cell, within a cell of the nearest
    # point of the box, and one that stayed inside is where it moved to.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim
    ptcls = create_particles(mesh)
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    shift = (np.array([1.5, 0.7, 0.3][:gdim]) / n).astype(dtype)
    xp = ptcls.x().data()
    xp += shift
    ids, target = by_id(comm, ptcls, xp.copy())
    leaving = np.any(target > 1.0, axis=1)
    assert np.count_nonzero(leaving) > 0

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    num_fell_back = ptcls.relocate(mesh._cpp_object, tree, global_tree,
                                   stop_facets=boundary_facets(mesh))

    # Every particle that left fell back to the search before stopping
    assert (comm.allreduce(num_fell_back, op=MPI.SUM)
            >= np.count_nonzero(leaving))
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == num_particles
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    assert all_ranks(comm, np.array_equal(ptcls.field("id").data()[:, 0],
                                          ptcls.global_ids()))

    ids_after, after = by_id(comm, ptcls, ptcls.x().data())
    assert np.array_equal(ids_after, ids)
    assert np.array_equal(after[~leaving], target[~leaving])
    tol = 64 * np.finfo(dtype).eps
    assert np.all(after[leaving].max(axis=1) <= 1.0 + tol)
    assert np.all(after[leaving].max(axis=1) >= 1.0 - tol)
    nearest = np.clip(target[leaving], 0.0, 1.0)
    assert np.all(np.abs(after[leaving] - nearest) <= 1.0 / n + tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_stopped_particles_move_normal_to_an_axis_aligned_facet(cell_type,
                                                                dtype):
    # On cells that are scaled reference cells, the nearest point in
    # reference coordinates is the nearest in space: a particle leaving
    # through x = 1 keeps its other coordinates.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm = mesh.comm
    ptcls = create_particles(mesh)

    xp = ptcls.x().data()
    xp[:, 0] += dtype(0.5 / n)
    ids, target = by_id(comm, ptcls, xp.copy())

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    ptcls.relocate(mesh._cpp_object, tree, global_tree,
                   stop_facets=boundary_facets(mesh))

    ids_after, after = by_id(comm, ptcls, ptcls.x().data())
    assert np.array_equal(ids_after, ids)
    expected = target.copy()
    expected[:, 0] = np.minimum(expected[:, 0], 1.0)
    assert np.max(np.abs(after - expected)) <= 8 * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_particles_leaving_through_other_facets_are_deleted(cell_type,
                                                            dtype):
    # Only x = 1 stops particles. One leaving through y = 1 alone is
    # deleted, as without stop facets, and every particle that does not
    # pass y = 1 is kept.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm = mesh.comm
    ptcls = create_particles(mesh)

    xp = ptcls.x().data()
    xp[:, :2] += dtype(0.5 / n)
    ids, target = by_id(comm, ptcls, xp.copy())
    kept = ids[target[:, 1] <= 1.0]
    deleted = ids[(target[:, 1] > 1.0 + 1e-3) & (target[:, 0] < 1.0 - 1e-3)]
    assert kept.size > 0
    assert deleted.size > 0
    assert np.count_nonzero(target[target[:, 1] <= 1.0, 0] > 1.0) > 0

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    walls = boundary_facets(mesh, lambda x: np.isclose(x[0], 1.0))
    ptcls.relocate(mesh._cpp_object, tree, global_tree, stop_facets=walls)

    ids_after, _ = by_id(comm, ptcls, ptcls.x().data())
    assert np.all(np.isin(kept, ids_after))
    assert not np.any(np.isin(deleted, ids_after))
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_particles_found_in_the_mesh_do_not_stop(dtype):
    # An L-shaped mesh, the unit square without x, y > 1/2. Particles
    # left of its re-entrant wall x = 1/2 move round the corner, to
    # below the wall y = 1/2, further beyond the first wall than beyond
    # their cell's lower facet, so their walks leave the mesh through
    # the wall. They are in the mesh, so the search places them where
    # they moved to, and they do not stop at the wall.
    n = 8
    square = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, cell_type=dolfinx.mesh.CellType.quadrilateral,
        dtype=dtype)
    tdim = square.topology.dim
    cells = dolfinx.mesh.locate_entities(
        square, tdim, lambda x: (x[0] < 0.5 + 1e-6) | (x[1] < 0.5 + 1e-6))
    mesh = dolfinx.mesh.create_submesh(square, tdim, cells)[0]
    comm = mesh.comm

    # In the cell left of the wall and above the corner
    num_cells = mesh.topology.index_map(tdim).size_local
    midpoints = dolfinx.mesh.compute_midpoints(
        mesh, tdim, np.arange(num_cells, dtype=np.int32))
    cell = np.flatnonzero(np.all(np.isclose(
        midpoints[:, :2], [0.5 - 0.5 / n, 0.5 + 0.5 / n]), axis=1))
    assert comm.allreduce(cell.size, op=MPI.SUM) == 1
    x = np.tile(np.array([[0.48, 0.52]], dtype=dtype), (cell.size, 1))
    ptcls = pyleopart.Particles(comm, x, cell.astype(np.int32))

    target = np.array([0.56, 0.49], dtype=dtype)
    ptcls.x().data()[:] = target
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    num_fell_back = ptcls.relocate(mesh._cpp_object, tree, global_tree,
                                   stop_facets=boundary_facets(mesh))

    assert comm.allreduce(num_fell_back, op=MPI.SUM) == 1
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == 1
    assert all_ranks(comm, np.all(ptcls.x().data() == target))
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_stop_facets_with_periodic_facets(cell_type, dtype):
    # Periodic in x, with the other boundaries stopping particles: every
    # particle moves most of a cell in each direction, and none is deleted.
    # Those passing x = 1 cross to x = 0, and those passing the other
    # upper boundaries stop on them, some after crossing.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim
    ptcls = create_particles(mesh)
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = [], []
    for side, shift in ((1.0, -1.0), (0.0, 1.0)):
        f = boundary_facets(mesh, lambda x, side=side: np.isclose(x[0], side))
        t = np.zeros((f.size, gdim), dtype=dtype)
        t[:, 0] = shift
        facets.append(f)
        translations.append(t)
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, np.concatenate(facets),
        np.concatenate(translations))

    shift = dtype(0.9 / n)
    xp = ptcls.x().data()
    xp += shift
    ids, target = by_id(comm, ptcls, xp.copy())
    crossing = target[:, 0] > 1.0
    stopping = np.any(target[:, 1:] > 1.0, axis=1)
    assert np.count_nonzero(crossing & stopping) > 0

    # Every exterior facet: those of the pairing stay periodic
    ptcls.relocate(mesh._cpp_object, tree, global_tree, periodic=periodic,
                   stop_facets=boundary_facets(mesh))

    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == num_particles
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    ids_after, after = by_id(comm, ptcls, ptcls.x().data())
    assert np.array_equal(ids_after, ids)
    tol = 64 * np.finfo(dtype).eps
    inside = ~crossing & ~stopping
    assert np.array_equal(after[inside], target[inside])
    assert np.all(np.abs(after[stopping, 1:].max(axis=1) - 1.0) <= tol)
    assert np.all(after[crossing & ~stopping, 0] <= shift + tol)
    expected = np.clip(target, 0.0, 1.0)
    d = np.abs(after.astype(np.float64) - expected)
    d[:, 0] = np.minimum(d[:, 0], 1.0 - d[:, 0])
    assert np.all(d <= 1.0 / n + tol)


TABLEAUS = [pyleopart.tableaus.order1.forward_euler(),
            pyleopart.tableaus.order4.classic()]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tableau", TABLEAUS)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_rk_stops_particles_at_a_wall(cell_type, tableau, dtype):
    # A constant velocity carries every particle into the wall x = 1,
    # some at a stage before the end of a step. None is deleted, and
    # after enough steps to cross the domain all are on the wall.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: np.vstack(
        [np.ones(x.shape[1])] + [np.zeros(x.shape[1])] * (gdim - 1)))

    ptcls = create_particles(mesh, 2)
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)
    tableau.check_and_create_fields(ptcls)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    walls = boundary_facets(mesh, lambda x: np.isclose(x[0], 1.0))

    dt, num_steps = 0.7 / n, 2 * n
    for step in range(num_steps):
        pyleopart.rk(mesh._cpp_object, tree, global_tree, ptcls, tableau,
                     lambda t: u._cpp_object, step * dt, dt,
                     stop_facets=walls)
        assert (comm.allreduce(ptcls.num_particles(), op=MPI.SUM)
                == num_particles)

    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    assert all_ranks(comm, np.all(np.abs(ptcls.x().data()[:, 0] - 1.0)
                                  <= 64 * np.finfo(dtype).eps))
    assert all_ranks(comm, np.array_equal(ptcls.field("id").data()[:, 0],
                                          ptcls.global_ids()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stop_facets_must_be_an_int32_array(dtype):
    mesh = create_box(dolfinx.mesh.CellType.triangle, dtype, 4)
    ptcls = create_particles(mesh)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    walls = boundary_facets(mesh)
    for bad in (walls.astype(np.int64), walls.tolist()):
        with pytest.raises(TypeError):
            ptcls.relocate(mesh._cpp_object, tree, global_tree,
                           stop_facets=bad)
