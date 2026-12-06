# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Relocation across periodic facets (PeriodicFacetPairing)"""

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


def create_box(cell_type, dtype, n, length=None):
    """A box [0, length[0]] x [0, length[1]] (x [0, length[2]]) with n
    cells in each direction, unit by default, with ghost cells"""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    length = [1.0] * tdim if length is None else length
    n = [n] * tdim if np.isscalar(n) else n
    corners = [[0.0] * tdim, length]
    if tdim == 2:
        return dolfinx.mesh.create_rectangle(
            MPI.COMM_WORLD, corners, n, cell_type=cell_type, dtype=dtype)
    return dolfinx.mesh.create_box(
        MPI.COMM_WORLD, corners, n, cell_type=cell_type, dtype=dtype)


def periodic_facets(mesh, axes, length):
    """The exterior facets of a box [0, length] in each of the given
    axes, and the translation of each: by -length on the upper side and
    +length on the lower"""
    gdim = mesh.geometry.dim
    fdim = mesh.topology.dim - 1
    facets, translations = [], []
    for a in axes:
        for side, shift in ((length[a], -length[a]), (0.0, length[a])):
            f = dolfinx.mesh.locate_entities_boundary(
                mesh, fdim, lambda x, a=a, side=side: np.isclose(x[a], side))
            t = np.zeros((f.size, gdim), dtype=mesh.geometry.x.dtype)
            t[:, a] = shift
            facets.append(f)
            translations.append(t)
    return (np.concatenate(facets).astype(np.int32),
            np.concatenate(translations))


def torus_distance(x, y, axes, length):
    """Largest distance between the rows of x and y in each component,
    modulo length in the periodic axes"""
    d = np.abs(np.asarray(x, dtype=np.float64)
               - np.asarray(y, dtype=np.float64))
    for a in axes:
        d[:, a] = np.minimum(d[:, a] % length[a],
                             length[a] - d[:, a] % length[a])
    return d.max(axis=1, initial=0.0)


def check_particles_in_their_cells(mesh, ptcls):
    cells = np.asarray(ptcls.particle_to_cell(), dtype=np.int32)
    dist = reference_distance(mesh, cells, ptcls.x().data())
    return np.all(dist <= containment_tol(mesh))


def all_ranks(comm, local_ok):
    return comm.allreduce(bool(local_ok), op=MPI.LAND)


def by_id(comm, ptcls, values):
    """Values of every particle on every process, ordered by global ID"""
    ids = np.concatenate(comm.allgather(np.asarray(ptcls.global_ids())))
    values = np.concatenate(comm.allgather(np.asarray(values)))
    return values[np.argsort(ids)]


def position_tol(dtype):
    return 32 * np.finfo(dtype).eps


@pytest.mark.parametrize("axes", ["x", "all"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_crosses_periodic_facets(cell_type, dtype, axes):
    # Every particle moves by half a cell in each periodic direction, so
    # those near the upper sides cross to the lower, and with every
    # direction periodic those near the upper corner cross two or three
    # facets. None is lost or falls back, and each lands where the
    # periodic move puts it, with its data and the field translated with
    # it.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    length = [1.0] * tdim
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim
    axes = [0] if axes == "x" else list(range(gdim))

    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    ids = np.asarray(ptcls.global_ids())
    ptcls.add_field("id", [1], np.int64)
    ptcls.field("id").data()[:, 0] = ids
    ptcls.add_field("x0", [gdim])
    ptcls.field("x0").data()[:] = ptcls.x().data()
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, axes, length)
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)

    shift = np.zeros(gdim, dtype=dtype)
    shift[axes] = 0.5 / n
    xp = ptcls.x().data()
    xp += shift
    expected = by_id(comm, ptcls, xp.copy())
    num_crossing = comm.allreduce(
        int(np.count_nonzero(np.any(xp[:, axes] > 1.0, axis=1))), op=MPI.SUM)
    assert num_crossing > 0

    num_fallback = comm.allreduce(
        ptcls.relocate(mesh._cpp_object, tree, global_tree,
                       periodic=periodic, translated_fields=["x0"]),
        op=MPI.SUM)
    assert num_fallback == 0
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == num_particles
    assert all_ranks(comm, np.array_equal(ptcls.field("id").data()[:, 0],
                                          ptcls.global_ids()))
    assert all_ranks(comm, check_particles_in_their_cells(mesh, ptcls))

    # Positions are in the domain, where the periodic move puts them
    xp = ptcls.x().data()
    tol = position_tol(dtype)
    assert all_ranks(comm, np.all((xp >= -tol) & (xp <= 1.0 + tol)))
    after = by_id(comm, ptcls, xp)
    assert np.all(torus_distance(after, expected, axes, length) < tol)

    # The translated field moved with the positions: it is still the
    # position before the move
    x0 = ptcls.field("x0").data()
    assert all_ranks(comm, np.all(np.abs(xp - shift - x0) < tol))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_translates_fields_by_the_translation(dtype):
    # On the box [1, 2] x [0, 1], particles crossing the lower side in x
    # are translated by +1 to positions near 2, which rounds them, so
    # their positions change by a little other than 1. The translated
    # field moves by the translation itself: from 0 to exactly 1.
    n = 8
    mesh = create_box(dolfinx.mesh.CellType.triangle, dtype, n)
    mesh.geometry.x[:, 0] += 1.0
    comm, gdim = mesh.comm, mesh.geometry.dim
    fdim = mesh.topology.dim - 1
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 20, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    ptcls.add_field("u", [gdim])

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = [], []
    for side, shift in ((2.0, -1.0), (1.0, 1.0)):
        f = dolfinx.mesh.locate_entities_boundary(
            mesh, fdim, lambda x, side=side: np.isclose(x[0], side))
        t = np.zeros((f.size, gdim), dtype=dtype)
        t[:, 0] = shift
        facets.append(f)
        translations.append(t)
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree,
        np.concatenate(facets).astype(np.int32), np.concatenate(translations))

    # Not a power of two, so that the positions below 1 use their last
    # bits
    xp = ptcls.x().data()
    xp[:, 0] -= dtype(0.7 / n)
    num_crossing = comm.allreduce(int(np.count_nonzero(xp[:, 0] < 1.0)),
                                  op=MPI.SUM)
    assert num_crossing > 0
    assert comm.allreduce(
        ptcls.relocate(mesh._cpp_object, tree, global_tree,
                       periodic=periodic, translated_fields=["u"]),
        op=MPI.SUM) == 0
    u = np.concatenate(comm.allgather(ptcls.field("u").data()))
    assert np.count_nonzero(u[:, 0]) == num_crossing
    assert np.all(np.isin(u[:, 0], (0.0, 1.0)))
    assert not np.any(u[:, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.quadrilateral])
def test_relocate_crosses_to_processes_that_are_not_neighbours(cell_type,
                                                               dtype):
    # A long strip is partitioned into pieces along its length, so on 3
    # or more processes its two ends, paired periodically, are on
    # processes that share no ghost cells. Particles crossing the end are
    # handed over to the other end directly.
    comm = MPI.COMM_WORLD
    n = [16 * comm.size, 2]
    length = [8.0 * comm.size, 1.0]
    mesh = create_box(cell_type, dtype, n, length)
    tdim = mesh.topology.dim

    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    ptcls.add_field("rank", [1], np.int32)
    ptcls.field("rank").data()[:] = comm.rank
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, [0], length)
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)

    h = length[0] / n[0]
    shift = np.array([0.5 * h, 0.0], dtype=dtype)
    xp = ptcls.x().data()
    xp += shift
    expected = by_id(comm, ptcls, xp.copy())
    assert ptcls.relocate(mesh._cpp_object, tree, global_tree,
                          periodic=periodic) == 0
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == num_particles
    assert all_ranks(comm, check_particles_in_their_cells(mesh, ptcls))
    after = by_id(comm, ptcls, ptcls.x().data())
    assert np.all(torus_distance(after, expected, [0], length)
                  < position_tol(dtype) * length[0])

    if comm.size < 3:
        return

    # Particles went from the processes holding one end to those holding
    # the other, which share no ghost cells if the partitioner cut the
    # strip into pieces along its length
    x_mid = mesh.geometry.x[:, 0]
    holds = comm.allgather((x_mid.min(initial=np.inf) < h,
                            x_mid.max(initial=-np.inf) > length[0] - h))
    lower = [r for r, (lo, _) in enumerate(holds) if lo]
    upper = [r for r, (_, hi) in enumerate(holds) if hi]
    neighbours = set(mesh.topology.index_map(tdim).owners)
    apart = all_ranks(comm, comm.rank not in upper
                      or not neighbours.intersection(lower))
    crossed = np.isin(ptcls.field("rank").data()[:, 0], upper)
    num_crossed = comm.allreduce(
        int(np.count_nonzero(crossed)) if comm.rank in lower else 0,
        op=MPI.SUM)
    assert num_crossed > 0
    if not apart:
        pytest.skip("The processes holding the ends of the strip are "
                    "neighbours in this partition")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_deletes_particles_leaving_through_other_facets(dtype):
    # Facets that are not periodic still delete the particles leaving
    # through them
    mesh = create_box(dolfinx.mesh.CellType.triangle, dtype, 8)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, [0], [1.0, 1.0])
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)

    xp = ptcls.x().data()
    xp[:, 1] += 0.5 / 8
    num_leaving = comm.allreduce(int(np.count_nonzero(xp[:, 1] > 1.0)),
                                 op=MPI.SUM)
    assert num_leaving > 0
    ptcls.relocate(mesh._cpp_object, tree, global_tree, periodic=periodic)
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) \
        == num_particles - num_leaving


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_subset_crosses_periodic_facets(dtype):
    # Relocating some particles only crosses periodic facets as relocating
    # every particle does
    mesh = create_box(dolfinx.mesh.CellType.quadrilateral, dtype, 8)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, [0, 1], [1.0, 1.0])
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)

    xp = ptcls.x().data()
    moving = np.flatnonzero(np.any(xp > 1.0 - 0.5 / 8, axis=1)).astype(
        np.int32)
    xp[moving] += 0.5 / 8
    assert ptcls.relocate(mesh._cpp_object, tree, global_tree, moving,
                          periodic=periodic) == 0
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == num_particles
    assert all_ranks(comm, check_particles_in_their_cells(mesh, ptcls))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_checks_translated_fields(dtype):
    mesh = create_box(dolfinx.mesh.CellType.triangle, dtype, 4)
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 1, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    other = np.float64 if dtype == np.float32 else np.float32
    ptcls.add_field("other_type", [2], other)
    ptcls.add_field("other_size", [3])

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, [0], [1.0, 1.0])
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)
    for name in ("other_type", "other_size"):
        with pytest.raises(ValueError, match=f'"{name}"'):
            ptcls.relocate(mesh._cpp_object, tree, global_tree,
                           periodic=periodic, translated_fields=[name])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pairing_with_a_translation_out_of_the_mesh_raises(dtype):
    mesh = create_box(dolfinx.mesh.CellType.triangle, dtype, 4)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, [0], [1.0, 1.0])
    with pytest.raises(RuntimeError):
        pyleopart.PeriodicFacetPairing(
            mesh._cpp_object, tree, global_tree, facets, 2 * translations)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_pairing_keeps_the_facets_of_owned_cells(cell_type, dtype):
    mesh = create_box(cell_type, dtype, 4)
    tdim = mesh.topology.dim
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, [0], [1.0] * tdim)
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)
    f_to_c = mesh.topology.connectivity(tdim - 1, tdim)
    num_owned = mesh.topology.index_map(tdim).size_local
    owned = [f for f in facets if f_to_c.links(f)[0] < num_owned]
    assert np.array_equal(periodic.facets(), np.sort(owned))
    assert periodic.facets().dtype == np.int32


TABLEAUS = [pyleopart.tableaus.order1.forward_euler(),
            pyleopart.tableaus.order4.classic(),
            pyleopart.tableaus.low_storage.order4.carpenter_kennedy()]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tableau", TABLEAUS)
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron])
def test_rk_crosses_periodic_facets(cell_type, tableau, dtype):
    # In a constant velocity on a domain periodic in every direction,
    # particles cross the boundaries, some at its corners, at stages and
    # at the ends of steps, and none is lost: each is where the exact
    # path, wrapped into the domain, puts it. The meshes are fine enough
    # that a particle left on the wrong side cannot walk across the
    # domain within the walk's limit, so it would be lost.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 16 if tdim == 2 else 10
    length = [1.0] * tdim
    mesh = create_box(cell_type, dtype, n)
    comm, gdim = mesh.comm, mesh.geometry.dim
    axes = list(range(gdim))
    velocity = np.array([1.0, 0.5, 0.25][:gdim])

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: np.tile(velocity[:, None], (1, x.shape[1])))

    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 2, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    start = by_id(comm, ptcls, ptcls.x().data().copy())
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)
    tableau.check_and_create_fields(ptcls)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    facets, translations = periodic_facets(mesh, axes, length)
    periodic = pyleopart.PeriodicFacetPairing(
        mesh._cpp_object, tree, global_tree, facets, translations)

    dt, num_steps = 0.5 / n, 2 * n + 1
    for step in range(num_steps):
        pyleopart.rk(mesh._cpp_object, tree, global_tree, ptcls, tableau,
                     lambda t: u._cpp_object, step * dt, dt,
                     periodic=periodic)

    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == num_particles
    assert all_ranks(comm, check_particles_in_their_cells(mesh, ptcls))
    after = by_id(comm, ptcls, ptcls.x().data())
    expected = start + num_steps * dt * velocity
    assert np.all(torus_distance(after, expected, axes, length)
                  < 1e3 * np.finfo(dtype).eps)
