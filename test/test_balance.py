# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart.cpp as pyleopart

CELL_TYPES = [dolfinx.mesh.CellType.triangle,
              dolfinx.mesh.CellType.quadrilateral,
              dolfinx.mesh.CellType.tetrahedron,
              dolfinx.mesh.CellType.hexahedron]
DTYPES = [np.float32, np.float64]

NP_PER_CELL = 6
NP_MIN = 4
NP_MAX = 8


def create_mesh(cell_type, dtype, deformed=False):
    tdim = dolfinx.mesh.cell_dim(cell_type)
    create = {2: dolfinx.mesh.create_unit_square,
              3: dolfinx.mesh.create_unit_cube}[tdim]
    mesh = create(MPI.COMM_WORLD, *[{2: 6, 3: 3}[tdim]] * tdim,
                  cell_type=cell_type, dtype=dtype)
    if deformed:
        # No cell is affine or a copy of another; the boundary stays
        x = mesh.geometry.x
        bump = np.prod(np.sin(np.pi * x[:, :tdim]), axis=1)
        for j in range(tdim):
            x[:, j] += 0.05 * bump * np.sin(3.0 * x[:, (j + 1) % tdim] + j)
    return mesh


def num_owned_cells(mesh):
    return mesh.topology.index_map(mesh.topology.dim).size_local


def assert_on_all_ranks(comm, local_ok, msg):
    ok = comm.allgather(bool(local_ok))
    failed = [rank for rank, rank_ok in enumerate(ok) if not rank_ok]
    assert not failed, f"{msg} (failed on ranks {failed})"


def linear(x, gdim):
    return np.stack([1.0 + (j + 1) * x[j] - x[(j + 1) % gdim]
                     for j in range(gdim)])


def linear_function(mesh):
    """A vector function that is linear in x, also on a deformed mesh."""
    gdim = mesh.geometry.dim
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
    f = dolfinx.fem.Function(V, dtype=mesh.geometry.x.dtype)
    f.interpolate(lambda x: linear(x, gdim))
    f.x.scatter_forward()
    return f


def counts(ptcls, num_cells):
    """Number of particles in each of the first num_cells cells."""
    n = np.zeros(num_cells, dtype=np.int64)
    offsets = ptcls.cell_offsets()
    held = min(num_cells, ptcls.num_cells())
    n[:held] = np.diff(offsets)[:held]
    return n


def create_unbalanced_particles(mesh):
    """Particles with NP_PER_CELL in each cell, except that on each
    process the first cell is empty, the second holds 2 and the third
    16 (where the process owns as many cells). Field "u" is 3 and "w"
    is 7, and "gid" holds each particle's global ID."""
    dtype = mesh.geometry.x.dtype
    gdim = mesh.geometry.dim
    num_cells = num_owned_cells(mesh)
    np_per_cell = np.full(num_cells, NP_PER_CELL, dtype=np.int32)
    np_per_cell[0:1] = 0
    np_per_cell[1:2] = 2
    np_per_cell[2:3] = 16
    x, cells = pyleopart.mesh_fill(
        mesh._cpp_object, np_per_cell, np.arange(num_cells, dtype=np.int32),
        seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    ptcls.add_field("u", [gdim])
    ptcls.add_field("w", [1])
    ptcls.add_field("gid", [1], dtype=np.int64)
    ptcls.field("u").data()[:] = 3.0
    ptcls.field("w").data()[:] = 7.0
    ptcls.field("gid").data()[:, 0] = ptcls.global_ids()
    return ptcls, np_per_cell


@pytest.mark.parametrize("deformed", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_balance_bounds_counts_and_interpolates(cell_type, dtype, deformed):
    mesh = create_mesh(cell_type, dtype, deformed)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    num_cells = num_owned_cells(mesh)
    f = linear_function(mesh)
    ptcls, n0 = create_unbalanced_particles(mesh)
    gids0 = ptcls.global_ids().copy()
    offsets0 = ptcls.cell_offsets().copy()
    num_global0 = comm.allreduce(ptcls.num_particles())

    num_deleted, num_added = pyleopart.balance_particles_per_cell(
        ptcls, mesh._cpp_object, NP_MIN, NP_MAX, [("u", f._cpp_object)])

    assert_on_all_ranks(
        comm, num_deleted == np.sum(np.maximum(n0 - NP_MAX, 0))
        and num_added == np.sum(np.maximum(NP_MIN - n0, 0)),
        "Wrong numbers of particles deleted and added")
    assert_on_all_ranks(
        comm, np.array_equal(counts(ptcls, num_cells),
                             np.clip(n0, NP_MIN, NP_MAX)),
        "Cells not within the bounds, or changed within them")

    # New particles carry zeros except in the field given a function
    w = ptcls.field("w").data()[:, 0]
    new = w == 0
    old = w == 7
    assert_on_all_ranks(
        comm, np.count_nonzero(new) == num_added and np.all(new | old),
        "New particles' field without a function is not zero")

    # Existing particles keep their data and global IDs, and the
    # survivors of the cell cut down are every other one
    gids = ptcls.global_ids()
    u = ptcls.field("u").data()
    assert_on_all_ranks(
        comm, np.all(u[old] == 3)
        and np.array_equal(gids[old], ptcls.field("gid").data()[old, 0]),
        "Existing particles' data changed")
    if num_cells > 2:
        kept = gids[ptcls.cell_offsets()[2]:ptcls.cell_offsets()[3]]
        expected = gids0[offsets0[2]:offsets0[3]][0::2]
    else:
        kept = expected = np.empty(0)
    assert_on_all_ranks(
        comm, np.array_equal(kept, expected),
        "Deleted particles are not evenly spaced through the cell")

    # New particles carry the function, and new global IDs
    x = ptcls.x().data()
    exact = linear(x[new].T, gdim).T
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert_on_all_ranks(
        comm, np.allclose(u[new], exact, rtol=tol, atol=tol),
        "New particles do not carry the function's value")
    new_gids = np.sort(np.concatenate(comm.allgather(gids[new])))
    assert np.array_equal(
        new_gids, num_global0 + np.arange(new_gids.size))

    # As interpolating at every particle gives them
    ptcls.add_field("u_all", [gdim])
    pyleopart.transfer_to_particles(ptcls, ptcls.field("u_all"),
                                    f._cpp_object)
    assert_on_all_ranks(
        comm, np.allclose(u[new], ptcls.field("u_all").data()[new],
                          rtol=tol, atol=tol),
        "New particles differ from transfer_to_particles")


@pytest.mark.parametrize("dtype", DTYPES)
def test_balance_within_bounds_changes_nothing(dtype):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, dtype)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, NP_PER_CELL, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    gids = ptcls.global_ids().copy()

    changed = pyleopart.balance_particles_per_cell(
        ptcls, mesh._cpp_object, NP_MIN, NP_MAX)

    assert_on_all_ranks(
        comm, tuple(changed) == (0, 0)
        and np.array_equal(ptcls.x().data(), x)
        and np.array_equal(ptcls.global_ids(), gids),
        "Particles within the bounds changed")


@pytest.mark.parametrize("dtype", DTYPES)
def test_balance_fills_positions_with_more_components_than_gdim(dtype):
    mesh = create_mesh(dolfinx.mesh.CellType.quadrilateral, dtype)
    comm = mesh.comm
    f = linear_function(mesh)
    ptcls = pyleopart.Particles(
        comm, np.empty((0, 3), dtype=dtype), np.empty(0, dtype=np.int32))
    ptcls.add_field("u", [2])

    pyleopart.balance_particles_per_cell(
        ptcls, mesh._cpp_object, NP_MIN, NP_MAX, [("u", f._cpp_object)])

    x = ptcls.x().data()
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert_on_all_ranks(
        comm, x.shape == (NP_MIN * num_owned_cells(mesh), 3)
        and np.all(x[:, 2] == 0)
        and np.allclose(ptcls.field("u").data(), linear(x.T, 2).T,
                        rtol=tol, atol=tol),
        "Padded positions not filled, or with the wrong values")


def test_balance_rejects_field_of_another_dtype():
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64)
    f = linear_function(mesh)
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, NP_PER_CELL, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    ptcls.add_field("u", [2], dtype=np.float32)
    with pytest.raises(ValueError, match="value type"):
        pyleopart.balance_particles_per_cell(
            ptcls, mesh._cpp_object, NP_MIN, NP_MAX, [("u", f._cpp_object)])
