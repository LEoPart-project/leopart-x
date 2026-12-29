# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Relocation stopping particles at exterior facets (stop_facets)"""

from mpi4py import MPI

import numpy as np
import pytest
from helpers.containment import (
    containment_tol,
    reference_coordinates,
    reference_distance,
)

import basix
import basix.ufl
import dolfinx
import leopart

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
    cells = np.asarray(ptcls.particle_to_cell, dtype=np.int32)
    dist = reference_distance(mesh, cells, ptcls.x.array)
    return np.all(dist <= containment_tol(mesh))


def all_ranks(comm, local_ok):
    return comm.allreduce(bool(local_ok), op=MPI.LAND)


def periodic_in_x(mesh, tree, global_tree):
    """Pairing of the facets of the unit box on x = 0 and x = 1"""
    dtype = mesh.geometry.x.dtype
    facets, translations = [], []
    for side, shift in ((1.0, -1.0), (0.0, 1.0)):
        f = boundary_facets(mesh, lambda x, side=side: np.isclose(x[0], side))
        t = np.zeros((f.size, mesh.geometry.dim), dtype=dtype)
        t[:, 0] = shift
        facets.append(f)
        translations.append(t)
    return leopart.relocate.PeriodicFacetPairing(
        mesh, tree, global_tree, np.concatenate(facets),
        np.concatenate(translations))


def skew(mesh):
    """Map the unit box onto itself, moving each node along one axis by
    a smooth function vanishing on the faces normal to it, so that the
    cells are skewed and the boundary is unchanged"""
    gdim = mesh.geometry.dim
    x = mesh.geometry.x
    x0 = x[:, :gdim].copy()
    for j in range(gdim):
        k = (j + 1) % gdim
        x[:, j] += (0.35 / np.pi * np.sin(np.pi * x0[:, j])
                    * np.sin(2 * np.pi * x0[:, k]))


def by_id(comm, ptcls, values):
    """Global IDs of every particle on every process, sorted, and the
    values of each in that order"""
    ids = np.concatenate(comm.allgather(np.asarray(ptcls.global_ids)))
    values = np.concatenate(comm.allgather(np.asarray(values)))
    order = np.argsort(ids)
    return ids[order], values[order]


def create_particles(mesh, np_per_cell=5):
    """Particles filling the mesh, with their global IDs in a property"""
    x, cells = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("id", [1], np.int64)
    ptcls.property("id").array[:, 0] = np.asarray(ptcls.global_ids)
    return ptcls


def relocate(ptcls, mesh, tree, global_tree, with_pidxs, **kwargs):
    """Relocate every particle, naming them all if with_pidxs"""
    args = (mesh, tree, global_tree)
    if with_pidxs:
        args += (np.arange(ptcls.num_particles, dtype=np.int32),)
    return ptcls.relocate(*args, **kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_stops_particles_at_the_boundary(cell_type, dtype):
    # Every particle moves by a cell and a half in x and less in the
    # other directions, so many leave the mesh, some beyond an edge or a
    # corner, and some after crossing to another process. With every
    # exterior facet a stop facet none is deleted: a particle that left
    # is on the boundary, in its cell, within the cell and a half it
    # moved of the nearest point of the box, and one that stayed inside
    # is where it moved to.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim
    ptcls = create_particles(mesh)
    num_particles = comm.allreduce(ptcls.num_particles, op=MPI.SUM)

    shift = (np.array([1.5, 0.7, 0.3][:gdim]) / n).astype(dtype)
    xp = ptcls.x.array
    xp += shift
    ids, target = by_id(comm, ptcls, xp.copy())
    leaving = np.any(target > 1.0, axis=1)
    assert np.count_nonzero(leaving) > 0

    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    num_fell_back = ptcls.relocate(mesh, tree, global_tree,
                                   stop_facets=boundary_facets(mesh))

    # Every particle that left fell back to the search before stopping
    assert (comm.allreduce(num_fell_back, op=MPI.SUM)
            >= np.count_nonzero(leaving))
    assert comm.allreduce(ptcls.num_particles, op=MPI.SUM) == num_particles
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    assert all_ranks(comm, np.array_equal(ptcls.property("id").array[:, 0],
                                          ptcls.global_ids))

    ids_after, after = by_id(comm, ptcls, ptcls.x.array)
    assert np.array_equal(ids_after, ids)
    assert np.array_equal(after[~leaving], target[~leaving])
    tol = 64 * np.finfo(dtype).eps
    assert np.all(after[leaving].max(axis=1) <= 1.0 + tol)
    assert np.all(after[leaving].max(axis=1) >= 1.0 - tol)
    nearest = np.clip(target[leaving], 0.0, 1.0)
    assert np.all(np.abs(after[leaving] - nearest) <= 1.5 / n + tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("with_pidxs", [False, True])
def test_stopped_particles_move_normal_to_an_axis_aligned_facet(
        with_pidxs, cell_type, dtype):
    # On cells that are scaled reference cells, the nearest point in
    # reference coordinates is the nearest in space: a particle leaving
    # through x = 1 keeps its other coordinates.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm = mesh.comm
    ptcls = create_particles(mesh)

    xp = ptcls.x.array
    xp[:, 0] += dtype(0.5 / n)
    ids, target = by_id(comm, ptcls, xp.copy())

    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    relocate(ptcls, mesh, tree, global_tree, with_pidxs,
             stop_facets=boundary_facets(mesh))

    ids_after, after = by_id(comm, ptcls, ptcls.x.array)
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

    xp = ptcls.x.array
    xp[:, :2] += dtype(0.5 / n)
    ids, target = by_id(comm, ptcls, xp.copy())
    kept = ids[target[:, 1] <= 1.0]
    deleted = ids[(target[:, 1] > 1.0 + 1e-3) & (target[:, 0] < 1.0 - 1e-3)]
    assert kept.size > 0
    assert deleted.size > 0
    assert np.count_nonzero(target[target[:, 1] <= 1.0, 0] > 1.0) > 0

    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    walls = boundary_facets(mesh, lambda x: np.isclose(x[0], 1.0))
    ptcls.relocate(mesh, tree, global_tree, stop_facets=walls)

    ids_after, _ = by_id(comm, ptcls, ptcls.x.array)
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
    ptcls = leopart.Particles(comm, x, cell.astype(np.int32))

    target = np.array([0.56, 0.49], dtype=dtype)
    ptcls.x.array[:] = target
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    num_fell_back = ptcls.relocate(mesh, tree, global_tree,
                                   stop_facets=boundary_facets(mesh))

    assert comm.allreduce(num_fell_back, op=MPI.SUM) == 1
    assert comm.allreduce(ptcls.num_particles, op=MPI.SUM) == 1
    assert all_ranks(comm, np.all(ptcls.x.array == target))
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("with_pidxs", [False, True])
def test_stop_facets_with_periodic_facets(with_pidxs, cell_type, dtype):
    # Periodic in x, with the other boundaries stopping particles: every
    # particle moves most of a cell in each direction, and none is deleted.
    # Those passing x = 1 cross to x = 0, and those passing the other
    # upper boundaries stop on them, some after crossing.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm = mesh.comm
    ptcls = create_particles(mesh)
    num_particles = comm.allreduce(ptcls.num_particles, op=MPI.SUM)

    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    periodic = periodic_in_x(mesh, tree, global_tree)

    shift = dtype(0.9 / n)
    xp = ptcls.x.array
    xp += shift
    ids, target = by_id(comm, ptcls, xp.copy())
    crossing = target[:, 0] > 1.0
    stopping = np.any(target[:, 1:] > 1.0, axis=1)
    assert np.count_nonzero(crossing & stopping) > 0

    # Every exterior facet: those of the pairing stay periodic
    relocate(ptcls, mesh, tree, global_tree, with_pidxs, periodic=periodic,
             stop_facets=boundary_facets(mesh))

    assert comm.allreduce(ptcls.num_particles, op=MPI.SUM) == num_particles
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    ids_after, after = by_id(comm, ptcls, ptcls.x.array)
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


TABLEAUS = [leopart.advect.tableaus.order1.forward_euler(),
            leopart.advect.tableaus.order4.classic()]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tableau", TABLEAUS)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_runge_kutta_stops_particles_at_a_wall(cell_type, tableau, dtype):
    # A constant velocity carries every particle into the wall x = 1,
    # some at a stage before the end of a step. None is deleted, and
    # after enough steps to cross the domain all are on the wall. The
    # other properties of the stopped particles go on evolving.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: np.vstack(
        [np.ones(x.shape[1])] + [np.zeros(x.shape[1])] * (gdim - 1)))

    ptcls = create_particles(mesh, 2)
    num_particles = comm.allreduce(ptcls.num_particles, op=MPI.SUM)
    ptcls.add_property("age", ())
    stepper = leopart.advect.RungeKutta(
        ptcls, tableau, {"x": u, "age": leopart.forms.expression(
            dolfinx.fem.Constant(mesh, dtype(1.0)), ptcls)})
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    walls = boundary_facets(mesh, lambda x: np.isclose(x[0], 1.0))

    dt, num_steps = 0.7 / n, 2 * n
    for step in range(num_steps):
        stepper.step(mesh, tree, global_tree, step * dt, dt,
                     stop_facets=walls)
        assert (comm.allreduce(ptcls.num_particles, op=MPI.SUM)
                == num_particles)

    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    assert all_ranks(comm, np.all(np.abs(ptcls.x.array[:, 0] - 1.0)
                                  <= 64 * np.finfo(dtype).eps))
    assert all_ranks(comm, np.allclose(
        ptcls.property("age").array, num_steps * dt,
        rtol=64 * np.finfo(dtype).eps, atol=0))
    assert all_ranks(comm, np.array_equal(ptcls.property("id").array[:, 0],
                                          ptcls.global_ids))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tableau", TABLEAUS)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_runge_kutta_stops_particles_with_periodic_facets(
        cell_type, tableau, dtype):
    # Periodic in x, with the wall y = 1 stopping particles. A constant
    # velocity carries every particle round in x and into the wall. None
    # is deleted, and after enough steps to cross the domain all are on
    # the wall.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: np.vstack(
        [np.ones(x.shape[1])] * 2 + [np.zeros(x.shape[1])] * (gdim - 2)))

    ptcls = create_particles(mesh, 2)
    num_particles = comm.allreduce(ptcls.num_particles, op=MPI.SUM)
    stepper = leopart.advect.RungeKutta(ptcls, tableau, {"x": u})
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    periodic = periodic_in_x(mesh, tree, global_tree)
    walls = boundary_facets(mesh, lambda x: np.isclose(x[1], 1.0))

    dt, num_steps = 0.7 / n, 2 * n
    for step in range(num_steps):
        stepper.step(mesh, tree, global_tree, step * dt, dt,
                     periodic=periodic, stop_facets=walls)
        assert (comm.allreduce(ptcls.num_particles, op=MPI.SUM)
                == num_particles)

    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    assert all_ranks(comm, np.all(np.abs(ptcls.x.array[:, 1] - 1.0)
                                  <= 64 * np.finfo(dtype).eps))
    assert all_ranks(comm, np.array_equal(ptcls.property("id").array[:, 0],
                                          ptcls.global_ids))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron])
def test_stopped_particles_are_nearest_in_reference_coordinates(cell_type,
                                                                dtype):
    # On skewed simplices, whose pull-back cannot fail, no particle is
    # deleted, and each that left is at the point P of its cell nearest
    # in reference coordinates to where it moved to, T: the point of the
    # reference cell with (T - P) . (v - P) <= 0 for every vertex v.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_box(cell_type, dtype, n)
    skew(mesh)
    comm, gdim = mesh.comm, mesh.geometry.dim
    ptcls = create_particles(mesh)
    num_particles = comm.allreduce(ptcls.num_particles, op=MPI.SUM)

    ptcls.add_property("target", [gdim], dtype)
    xp = ptcls.x.array
    xp += (np.array([1.5, 0.7, 0.3][:gdim]) / n).astype(dtype)
    ptcls.property("target").array[:] = xp
    assert comm.allreduce(np.count_nonzero(np.any(xp > 1.0, axis=1)),
                          op=MPI.SUM) > 0

    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    ptcls.relocate(mesh, tree, global_tree,
                   stop_facets=boundary_facets(mesh))

    assert comm.allreduce(ptcls.num_particles, op=MPI.SUM) == num_particles
    assert all_ranks(comm, particles_in_their_cells(mesh, ptcls))
    x, target = ptcls.x.array, ptcls.property("target").array
    left = np.any(target > 1.0, axis=1)
    assert all_ranks(comm, np.array_equal(x[~left], target[~left]))

    cells = np.asarray(ptcls.particle_to_cell, dtype=np.int32)[left]
    P = reference_coordinates(mesh, cells, x[left])
    T = reference_coordinates(mesh, cells, target[left])
    vertices = basix.geometry(basix.CellType[cell_type.name])
    beyond = np.einsum("pi,pvi->pv", T - P, vertices[None] - P[:, None])
    assert all_ranks(comm, np.all(beyond <= 1024 * np.finfo(dtype).eps))


def test_stop_facets_on_pyramids_raise():
    # A cube of six pyramids, all on the first process, which alone
    # passes stop facets: every process raises.
    comm = MPI.COMM_WORLD
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1],
                  [1, 0, 1], [0, 1, 1], [1, 1, 1], [0.5, 0.5, 0.5]],
                 dtype=np.float64)
    bases = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [2, 3, 6, 7],
             [0, 2, 4, 6], [1, 3, 5, 7]]
    cells = np.array([[*base, 8] for base in bases], dtype=np.int64)
    num_local = 1 if comm.rank == 0 else 0
    mesh = dolfinx.mesh.create_mesh(
        comm, cells[:6 * num_local],
        basix.ufl.element("Lagrange", "pyramid", 1, shape=(3,)),
        x[:9 * num_local])
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    ptcls = leopart.Particles(
        comm, np.full((num_local, 3), 0.25), np.zeros(num_local, np.int32))

    with pytest.raises(ValueError, match="pyramids"):
        ptcls.relocate(mesh, tree, global_tree,
                       stop_facets=np.zeros(num_local, dtype=np.int32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stop_facets_must_be_an_int32_array(dtype):
    mesh = create_box(dolfinx.mesh.CellType.triangle, dtype, 4)
    ptcls = create_particles(mesh)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    walls = boundary_facets(mesh)
    for bad in (walls.astype(np.int64), walls.tolist()):
        with pytest.raises(TypeError):
            ptcls.relocate(mesh, tree, global_tree,
                           stop_facets=bad)
