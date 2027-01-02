# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

import gc

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart


def i32(values):
    """values as an int32 array, the dtype of cells and particle
    indices"""
    return np.array(values, dtype=np.int32)


def check_sorted_and_compact(p):
    """Particles are stored in increasing cell order with no deleted
    slots, and each cell's particles are the index range given by the
    cell offsets."""
    p2c = p.particle_to_cell
    offsets = p.cell_offsets
    assert offsets[0] == 0
    assert offsets[-1] == len(p2c) == p.num_particles
    assert len(offsets) == p.num_cells + 1
    assert np.all(np.diff(offsets) >= 0)
    cells = np.arange(p.num_cells, dtype=np.int32)
    assert np.array_equal(p2c, np.repeat(cells, np.diff(offsets)))


def tagged_particles(cells, comm=MPI.COMM_SELF):
    """Particles in the given cells, with positions and a property "tag"
    recording the order in which they were given."""
    cells = np.asarray(cells, dtype=np.int32)
    x = np.arange(cells.size * 3, dtype=np.float64).reshape((-1, 3))
    p = leopart.Particles(comm, x, cells)
    p.add_property("tag", [1])
    p.property("tag").array[:, 0] = p.x.array[:, 0] / 3
    return p


def tags(p):
    return p.property("tag").array[:, 0].astype(int)


def test_empty_create():
    x = np.zeros((0, 3), dtype=np.float64)
    p = leopart.Particles(MPI.COMM_SELF, x, i32([]))
    assert p.num_particles == 0
    assert p.num_cells == 0
    assert np.array_equal(p.cell_offsets, [0])
    assert len(p.particle_to_cell) == 0
    assert len(p.global_ids) == 0


def test_simple_create():
    x = np.array([[1, 2, 3]], dtype=np.float64)
    p = leopart.Particles(MPI.COMM_SELF, x, i32([0]))
    assert np.array_equal(p.cell_offsets, [0, 1])
    assert np.all(p.x.array[0] == [1, 2, 3])


def test_create_sorts_by_cell():
    # Stable: particles in the same cell keep the order given. Particles
    # with a negative cell are dropped.
    cells = np.array([2, 0, 1, -1, 0, 2, 1], dtype=np.int32)
    x = np.arange(cells.size * 3, dtype=np.float64).reshape((-1, 3))
    p = leopart.Particles(MPI.COMM_SELF, x, cells)
    check_sorted_and_compact(p)
    assert np.array_equal(p.cell_offsets, [0, 2, 4, 6])
    assert np.array_equal(p.x.array, x[[1, 4, 2, 6, 0, 5]])


def test_add_property():
    n = 20
    x = np.random.default_rng().random((n, 3))
    p = leopart.Particles(MPI.COMM_SELF, x, i32([0] * n))
    assert np.array_equal(p.cell_offsets, [0, n])
    p.add_property("w", [3])
    assert p.property("w").value_shape == [3]
    assert p.property("w").array.dtype == np.float64
    assert not np.any(p.property("w").array)
    p.add_property("u", [3, 2])
    u = p.property("u")
    assert u.value_shape == [3, 2]
    assert u.value_size == 6
    assert u.array.shape == (n, 3, 2)
    s = p.add_property("s", ())
    assert s.value_shape == []
    assert s.value_size == 1
    assert s.array.shape == (n,)
    # Views of the particles' data, a value's components in row-major
    # order
    u.array[:, 2, 1] = 4
    s.array[:] = 5
    assert np.all(p.property("u")._cpp_object.data()[:, 5] == 4)
    assert np.all(p.property("s").array == 5)
    # Assigning to the property copies into the particles' data
    s.array += 2
    assert np.all(p.property("s").array == 7)
    u.array = 3
    assert np.all(p.property("u")._cpp_object.data() == 3)
    with pytest.raises(IndexError):
        p.property("r")
    with pytest.raises(ValueError, match="already in use"):
        p.add_property("w", [1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int8,
                                   np.int32, np.int64])
def test_add_property_with_dtype(dtype):
    n = 5
    x = np.random.default_rng().random((n, 3))
    p = leopart.Particles(MPI.COMM_SELF, x, i32([0] * n))
    p.add_property("f", [2], dtype)
    f = p.property("f")
    assert type(f._cpp_object).__name__ == f"Property_{np.dtype(dtype).name}"
    assert f.array.dtype == dtype
    assert f.array.shape == (n, 2)
    assert f.array[0].dtype == dtype
    assert not np.any(f.array)


def test_add_property_returns_the_property():
    p = leopart.Particles(MPI.COMM_SELF, np.zeros((4, 3)), i32([0] * 4))
    f = p.add_property("f", [2], np.int32)
    assert f.name == "f"
    f.array[:] = 3
    assert np.all(p.property("f").array == 3)


@pytest.mark.parametrize("xdim", [2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interpolate_function_of_positions(xdim, dtype):
    n = 7
    x = np.random.default_rng(3).random((n, xdim)).astype(dtype)
    p = leopart.Particles(MPI.COMM_SELF, x, i32([0] * n))
    x = p.x.array.copy()
    shapes = []

    def scalar(x):
        shapes.append((x.shape, x.dtype))
        return 2 * x[0] - x[1] + x[2]

    s = p.add_property("s", [1])
    s.interpolate(scalar)
    assert shapes == [((3, n), dtype)]
    x2 = x[:, 2] if xdim == 3 else 0
    assert np.array_equal(s.array[:, 0], 2 * x[:, 0] - x[:, 1] + x2)
    if xdim == 3:
        s.interpolate(lambda x: x[2])
        assert np.array_equal(s.array[:, 0], x[:, 2])

    # Values of shape (value size, number of particles), in the order
    # of the property's components, and cast to its type
    t = p.add_property("t", [2, 2], np.int32)
    t.interpolate(lambda x: np.stack([10 * x[0], x[1], -x[0], 5 * x[1]]))
    assert np.array_equal(t.array, np.c_[
        10 * x[:, 0], x[:, 1], -x[:, 0], 5 * x[:, 1]].astype(
            np.int32).reshape(n, 2, 2))
    s.interpolate(lambda x: x[:1])
    assert np.array_equal(s.array[:, 0], x[:, 0])

    # Into the positions, from the positions before the call
    p.x.interpolate(lambda x: x[:xdim][::-1] + 1)
    assert np.array_equal(p.x.array, x[:, ::-1] + 1)

    with pytest.raises(ValueError, match="reshape"):
        t.interpolate(scalar)


def test_add_property_rejects_unsupported_dtype():
    p = leopart.Particles(MPI.COMM_SELF, np.zeros((1, 3)), i32([0]))
    for dtype in [np.uint8, np.complex128, bool]:
        with pytest.raises(TypeError, match="Unsupported property dtype"):
            p.add_property("f", [1], dtype)
    assert not p.property_exists("f")


def test_typed_properties_follow_their_particles():
    # Adding and deleting particles sorts every property, whatever its type
    p = tagged_particles([1, 0, 1])
    p.add_property("i32", [1], np.int32)
    p.add_property("i64", [2], np.int64)
    p.add_property("f32", [1], np.float32)
    p.add_property("i8", [1], np.int8)
    t = tags(p)
    p.property("i32").array[:, 0] = t
    p.property("i64").array[:] = np.c_[t, -t]
    p.property("f32").array[:, 0] = t
    p.property("i8").array[:, 0] = -t
    p.delete_particles(i32([0]))
    p.add_particles(np.array([[9.0, 0.0, 0.0]]), i32([0]))
    t = tags(p)
    new = p.global_ids == 3
    assert np.count_nonzero(new) == 1
    assert np.array_equal(np.sort(t[~new]), [0, 2])
    assert np.array_equal(p.property("i32").array[~new, 0], t[~new])
    assert np.array_equal(p.property("i64").array[~new], np.c_[t, -t][~new])
    assert np.array_equal(p.property("f32").array[~new, 0], t[~new])
    assert np.array_equal(p.property("i8").array[~new, 0], -t[~new])
    assert not np.any(p.property("i32").array[new])
    assert not np.any(p.property("i64").array[new])
    assert not np.any(p.property("f32").array[new])
    assert not np.any(p.property("i8").array[new])


def test_property_survives_adding_properties():
    n = 20
    x = np.random.default_rng().random((n, 3))
    p = leopart.Particles(MPI.COMM_SELF, x, i32([0] * n))
    p.add_property("a", [2])
    a = p.property("a")
    for i in range(50):
        p.add_property(f"b{i}", [i % 3 + 1])
    assert a.name == "a"
    assert a.value_shape == [2]
    a.array[:] = 3.0
    assert np.array_equal(p.property("a").array, np.full((n, 2), 3.0))
    for i in range(50):
        assert p.property(f"b{i}").array.shape == (n, i % 3 + 1)


def test_add_particles():
    # One particle in each of cells 0, ..., 19
    n = 20
    p = tagged_particles(np.arange(n))
    p.property("tag").array[:, 0] += 1

    x_new = np.random.default_rng().random((3, 3))
    new = p.add_particles(x_new, i32([12, 3, 12]))
    check_sorted_and_compact(p)
    assert p.num_particles == n + 3

    # New particles follow the existing particles of their cell, in the
    # order given, and are returned in the order given
    assert new.dtype == np.int32
    assert np.array_equal(new, [14, 4, 15])
    assert np.array_equal(p.x.array[new], x_new)
    assert np.array_equal(p.particle_to_cell[new], [12, 3, 12])

    # New particles' properties are zero, and existing particles keep theirs
    assert np.array_equal(tags(p)[new], [0, 0, 0])
    old = np.setdiff1d(np.arange(n + 3), new)
    assert np.array_equal(tags(p)[old], np.arange(1, n + 1))

    # Adding to a cell beyond the last extends the cell offsets
    new = p.add_particles(np.zeros((1, 3)), i32([n + 4]))
    check_sorted_and_compact(p)
    assert p.num_cells == n + 5
    assert np.array_equal(new, [n + 3])

    with pytest.raises(ValueError, match="non-negative"):
        p.add_particles(np.zeros((1, 3)), i32([-1]))
    with pytest.raises(ValueError, match="shape"):
        p.add_particles(np.zeros((2, 3)), i32([0]))
    check_sorted_and_compact(p)
    assert p.num_particles == n + 4


def test_add_particles_with_initial_values():
    # One particle in each of cells 0, ..., 9
    n = 10
    p = tagged_particles(np.arange(n))
    p.property("tag").array[:, 0] += 1
    p.add_property("v", [2, 3])
    p.add_property("i64", [1], np.int64)
    p.add_property("f32", [], np.float32)
    p.add_property("untouched", [2])

    cells = i32([7, 2, 7])
    x_new = np.random.default_rng().random((3, 3))
    v_new = np.arange(18, dtype=np.float64).reshape((3, 2, 3)) + 0.5
    new = p.add_particles(x_new, cells, {
        "tag": np.array([[-1.0], [-2.0], [-3.0]]),
        "v": v_new,
        "i64": np.array([[2**40], [-5], [7]], dtype=np.int64),
        "f32": np.array([0.25, 1.5, -2.0], dtype=np.float32),
    })
    check_sorted_and_compact(p)
    assert p.num_particles == n + 3
    assert np.array_equal(new, [9, 3, 10])
    assert np.array_equal(p.x.array[new], x_new)

    # New particles take the given values, and properties not named are zero
    assert np.array_equal(p.property("tag").array[new, 0], [-1, -2, -3])
    assert np.array_equal(p.property("v").array[new], v_new)
    assert np.array_equal(p.property("i64").array[new, 0], [2**40, -5, 7])
    assert p.property("f32").array.dtype == np.float32
    assert np.array_equal(p.property("f32").array[new], [0.25, 1.5, -2.0])
    assert not np.any(p.property("untouched").array)

    # Existing particles keep their data
    old = np.setdiff1d(np.arange(n + 3), new)
    assert np.array_equal(tags(p)[old], np.arange(1, n + 1))
    assert not np.any(p.property("v").array[old])
    assert not np.any(p.property("i64").array[old])

    # An empty dict, or no particles, are allowed
    p.add_particles(np.zeros((1, 3)), i32([0]), {})
    p.add_particles(np.zeros((0, 3)), i32([]), {"v": np.zeros((0, 6))})
    assert p.num_particles == n + 4


def test_add_particles_rejects_bad_initial_values():
    p = tagged_particles([0, 1])
    p.add_property("v", [3])
    x = np.zeros((2, 3))
    cells = i32([0, 1])
    with pytest.raises(IndexError):
        p.add_particles(x, cells, {"missing": np.zeros((2, 1))})
    with pytest.raises(ValueError, match="shape"):
        p.add_particles(x, cells, {"v": np.zeros((2, 2))})
    with pytest.raises(ValueError, match="shape"):
        p.add_particles(x, cells, {"v": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="shape"):
        p.add_particles(x, cells, {"v": np.zeros(6)})
    with pytest.raises(TypeError, match="property names"):
        p.add_particles(x, cells, {0: np.zeros((2, 3))})
    # Values must be arrays of the property's dtype, not converted
    with pytest.raises(TypeError, match="dtype float64"):
        p.add_particles(x, cells, {"v": np.zeros((2, 3), np.float32)})
    with pytest.raises(TypeError, match="dtype float64"):
        p.add_particles(x, cells, {"v": [[0.0] * 3] * 2})
    with pytest.raises(TypeError, match="C-contiguous"):
        p.add_particles(x, cells, {"v": np.zeros((3, 2)).T})
    # Nothing was added, and existing data is intact
    check_sorted_and_compact(p)
    assert p.num_particles == 2
    assert np.array_equal(tags(p), [0, 1])
    assert np.array_equal(p.global_ids, [0, 1])


def test_delete_particles():
    p = tagged_particles([2, 0, 1, 0, 2, 1])
    assert np.array_equal(tags(p), [1, 3, 2, 5, 0, 4])

    # Delete the second particle of cell 0 and the first of cell 2.
    # The rest keep their order and data.
    p.delete_particles(i32([1, 4]))
    check_sorted_and_compact(p)
    assert np.array_equal(p.cell_offsets, [0, 1, 3, 4])
    assert np.array_equal(tags(p), [1, 2, 5, 4])
    assert np.array_equal(p.x.array[:, 0], 3 * tags(p))

    with pytest.raises(IndexError):
        p.delete_particles(i32([4]))
    with pytest.raises(IndexError):
        p.delete_particles(i32([-1]))
    check_sorted_and_compact(p)
    assert p.num_particles == 4

    # Emptying a cell keeps it, with no particles
    p.delete_particles(i32([0]))
    check_sorted_and_compact(p)
    assert np.array_equal(p.cell_offsets, [0, 0, 2, 3])


def test_views_share_storage():
    p = tagged_particles([1, 0, 1])

    # Property data and positions are writable views of the particles' data
    p.property("tag").array[:] = 7.0
    assert np.array_equal(p.property("tag").array, np.full((3, 1), 7.0))
    p.x.array[0] = -1.0
    assert np.array_equal(p.x.array[0], np.full(3, -1.0))

    # The cell maps are read-only views
    offsets = p.cell_offsets
    p2c = p.particle_to_cell
    assert offsets.dtype == np.int32
    assert p2c.dtype == np.int32
    assert np.shares_memory(offsets, p.cell_offsets)
    assert np.shares_memory(p2c, p.particle_to_cell)
    with pytest.raises(ValueError, match="read-only"):
        offsets[0] = 1
    with pytest.raises(ValueError, match="read-only"):
        p2c[0] = 1

    # A view keeps the particles alive
    del p
    gc.collect()
    assert np.array_equal(offsets, [0, 1, 3])
    assert np.array_equal(p2c, [0, 1, 1])


@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron])
def test_relocation_sorts_by_cell(cell_type):
    comm = MPI.COMM_WORLD
    if cell_type == dolfinx.mesh.CellType.triangle:
        mesh = dolfinx.mesh.create_unit_square(comm, 6, 6, cell_type)
    else:
        mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3, cell_type)

    x, _ = leopart.generation.mesh_fill(mesh, 3, seed=1)
    x = np.c_[x, np.zeros((x.shape[0], 3 - x.shape[1]))]

    # Store the particles in reverse order, all in cell 0, so relocation
    # moves nearly all of them, and tag each with its position to check
    # its data follows it
    x = np.ascontiguousarray(x[::-1])
    p = leopart.Particles(comm, x, np.zeros(x.shape[0], dtype=np.int32))
    p.add_property("tag", [3])
    p.property("tag").array[:] = p.x.array
    p.add_property("id", [1], np.int64)
    p.property("id").array[:, 0] = p.global_ids

    # Delete one
    if p.num_particles > 0:
        p.delete_particles(i32([0]))
    n_global = comm.allreduce(p.num_particles, op=MPI.SUM)
    ids_before = np.sort(np.concatenate(comm.allgather(p.global_ids)))

    trees = leopart.relocate.create_relocation_trees(mesh)
    p.relocate_bbox(mesh, *trees)

    check_sorted_and_compact(p)
    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    assert p.num_cells == num_cells
    assert comm.allreduce(p.num_particles, op=MPI.SUM) == n_global
    assert np.array_equal(p.property("tag").array, p.x.array)

    # Global IDs are sorted and sent with the particles' data
    assert np.array_equal(p.property("id").array[:, 0], p.global_ids)
    ids_after = np.sort(np.concatenate(comm.allgather(p.global_ids)))
    assert np.array_equal(ids_after, ids_before)


def test_relocate_rejects_invalid_indices():
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    x, c = leopart.generation.mesh_fill(mesh, 2, seed=1)
    x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(comm, x, c)
    n = p.num_particles
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

    # Every rank throws before any communication, so none is left waiting
    for pidxs in (i32([n]), i32([-1])):
        with pytest.raises(IndexError):
            p.relocate_bbox(mesh, tree, global_tree, pidxs)
        with pytest.raises(IndexError):
            p.relocate_bbox_on_proc(mesh, tree, pidxs)
    assert p.num_particles == n
    check_sorted_and_compact(p)


def test_global_ids_numbered_in_order():
    # Rank r gives r + 2 particles, in decreasing cell order, the first
    # of which is dropped. Each rank's kept particles are numbered in the
    # order given, after those of lower ranks.
    comm = MPI.COMM_WORLD
    n = comm.rank + 2
    cells = np.arange(n, dtype=np.int32)[::-1].copy()
    cells[0] = -1
    p = tagged_particles(cells, comm)
    assert p.global_ids.dtype == np.int64
    assert MPI.Comm.Compare(p.comm, comm) in (MPI.IDENT, MPI.CONGRUENT)

    # The tag is the position in the order given; the kept particles are
    # tagged 1, ..., n - 1
    offset = sum(r + 1 for r in range(comm.rank))
    assert np.array_equal(p.global_ids, offset + tags(p) - 1)

    # Each global ID stays with its particle when the storage is sorted
    # again
    p.delete_particles(i32([0]))
    assert np.array_equal(p.global_ids, offset + tags(p) - 1)


def test_add_particles_assigns_new_global_ids():
    # add_particles is collective. Rank r adds r particles, so rank 0
    # adds none; IDs continue from the largest assigned, in rank order,
    # and IDs of deleted particles are not reused.
    comm = MPI.COMM_WORLD
    p = tagged_particles([0, 1], comm)
    n_global = 2 * comm.size
    p.delete_particles(i32([0]))

    k = comm.rank
    new = p.add_particles(np.zeros((k, 3)), i32([1] * k))
    offset = sum(range(comm.rank))
    assert np.array_equal(
        p.global_ids[new],
        np.arange(n_global + offset, n_global + offset + k))

    all_ids = np.concatenate(comm.allgather(p.global_ids))
    assert np.unique(all_ids).size == all_ids.size


def test_global_ids_are_read_only():
    p = tagged_particles([1, 0, 1])
    ids = p.global_ids
    assert np.shares_memory(ids, p.global_ids)
    with pytest.raises(ValueError, match="read-only"):
        ids[0] = 1


def test_relocate_rejects_other_communicator():
    comm = MPI.COMM_WORLD
    if comm.size == 1:
        pytest.skip("Every communicator of one process is congruent")
    mesh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    x, c = leopart.generation.mesh_fill(mesh, 2, seed=1)
    x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(MPI.COMM_SELF, x, c)
    trees = leopart.relocate.create_relocation_trees(mesh)

    # Every rank throws before any communication
    with pytest.raises(ValueError, match="communicator"):
        p.relocate_bbox(mesh, *trees)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_position_dtype_selects_class(dtype):
    # Particles() holds the class for the dtype of the positions. Its
    # properties default to that dtype.
    x = np.arange(6, dtype=dtype).reshape((2, 3))
    p = leopart.Particles(MPI.COMM_SELF, x, i32([0, 0]))
    name = np.dtype(dtype).name
    assert type(p._cpp_object).__name__ == f"Particles_{name}"
    assert p.x.array.dtype == dtype
    assert np.array_equal(p.x.array, x)
    p.add_property("f", [1])
    assert type(p.property("f")._cpp_object).__name__ == f"Property_{name}"

    # By keyword, and with no particles
    p = leopart.Particles(comm=MPI.COMM_SELF, x=np.zeros((0, 3), dtype),
                          cells=i32([]))
    assert type(p._cpp_object).__name__ == f"Particles_{name}"


def test_bindings_reject_conversion():
    # Array arguments must be C-contiguous NumPy arrays of exactly the
    # dtype bound, viewed rather than converted; anything else is
    # rejected
    x = np.zeros((2, 3))
    cells = i32([0, 0])
    for bad_x in (np.zeros((2, 3), dtype=np.int32),
                  np.zeros((2, 3), dtype=np.float16),
                  x.tolist(),
                  np.zeros((3, 2)).T,
                  np.zeros(6)):
        with pytest.raises(TypeError):
            leopart.Particles(MPI.COMM_SELF, bad_x, cells)
    for bad_cells in (cells.astype(np.int64), cells.tolist(),
                      i32([0, 0, 0, 0])[::2]):
        with pytest.raises(TypeError):
            leopart.Particles(MPI.COMM_SELF, x, bad_cells)

    p = leopart.Particles(MPI.COMM_SELF, x, cells)
    with pytest.raises(TypeError):
        p.add_particles(x.astype(np.float32), cells)
    with pytest.raises(TypeError):
        p.add_particles(x, cells.tolist())
    for bad_pidxs in (np.array([0], dtype=np.int64), [0]):
        with pytest.raises(TypeError):
            p.delete_particles(bad_pidxs)
    assert p.num_particles == 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_rejects_mesh_of_other_dtype(dtype):
    other = np.float64 if dtype == np.float32 else np.float32
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2, dtype=other)
    p = leopart.Particles(mesh.comm, np.zeros((0, 2), dtype=dtype), i32([]))
    trees = leopart.relocate.create_relocation_trees(mesh)
    with pytest.raises(TypeError):
        p.relocate_bbox(mesh, *trees)


def test_transfer_rejects_property_of_other_dtype():
    # The property must have the dtype of the function, which is that of the
    # mesh and the positions
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, 2, 2, dtype=np.float32)
    x, cells = leopart.generation.mesh_fill(mesh, 3, seed=1)
    p = leopart.Particles(mesh.comm, x, cells)
    p.add_property("v", [1], np.float64)
    V = dolfinx.fem.functionspace(mesh, ("DG", 0))
    u = dolfinx.fem.Function(V, dtype=np.float32)
    with pytest.raises(TypeError):
        leopart.transfer.transfer_to_particles(p, p.property("v"), u)
    with pytest.raises(TypeError):
        leopart.transfer.transfer_to_function(u, p, p.property("v"))


def test_float32_positions_kept_through_add_and_relocate():
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, 4, 4, dtype=np.float32)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    p = leopart.Particles(mesh.comm, x, cells)

    # Positions are stored, sorted and sent between processes as float32,
    # so they come back bit-identical
    x_new = np.array([[1 / 3, 2 / 3]], dtype=np.float32)
    p.add_particles(x_new, i32([0]))
    trees = leopart.relocate.create_relocation_trees(mesh)
    p.relocate_bbox(mesh, *trees)
    # Every process added the particle, and it is found exactly once
    # per process
    x_all = np.concatenate(mesh.comm.allgather(p.x.array))
    assert x_all.dtype == np.float32
    assert np.count_nonzero(np.all(x_all == x_new[0], axis=1)) \
        == mesh.comm.size


def _from_points_data(rng, num_points, gdim, dtype):
    """Points in and outside the unit square or cube, and values of two
    properties that are functions of the position"""
    x = rng.random((num_points, gdim))
    x[::7] += 1.5
    x = x.astype(dtype)
    return x, {"u": np.ascontiguousarray(2.0 * x[:, :2] + 1.0),
               "tag": np.floor(100 * x[:, 0]).astype(np.int32)}


def _check_from_points(mesh, tree, global_tree, p, num_inside):
    """Every point inside the mesh is a particle of one process, in its
    cell, with its values"""
    assert mesh.comm.allreduce(p.num_particles, op=MPI.SUM) == num_inside
    x = p.x.array
    assert np.all((x >= 0.0) & (x <= 1.0))
    assert p.property("u").array.dtype == x.dtype
    assert p.property("tag").array.dtype == np.int32
    assert np.array_equal(p.property("u").array, 2.0 * x[:, :2] + 1.0)
    assert np.array_equal(p.property("tag").array,
                          np.floor(100 * x[:, 0]).astype(np.int32))

    # Relocating again moves none
    cells, ids = p.particle_to_cell.copy(), p.global_ids.copy()
    p.relocate_bbox(mesh, tree, global_tree)
    assert np.array_equal(p.particle_to_cell, cells)
    assert np.array_equal(p.global_ids, ids)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("num_cells", [1, 4])
def test_from_points_of_one_process(dtype, cell_type, num_cells):
    """One process passes every point and the rest none. With one cell
    a side, some processes own no cells."""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    create = {2: dolfinx.mesh.create_unit_square,
              3: dolfinx.mesh.create_unit_cube}[tdim]
    mesh = create(MPI.COMM_WORLD, *[num_cells] * tdim, cell_type=cell_type,
                  dtype=dtype)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

    x, values = _from_points_data(np.random.default_rng(5), 300, tdim, dtype)
    num_inside = np.count_nonzero(np.all(x <= 1.0, axis=1))
    if mesh.comm.rank != mesh.comm.size - 1:
        x = x[:0]
        values = {name: v[:0] for name, v in values.items()}

    p = leopart.Particles.from_points(mesh, tree, global_tree, x, values)
    _check_from_points(mesh, tree, global_tree, p, num_inside)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_from_points_of_every_process(dtype):
    """Each process passes points of its own, anywhere in the mesh"""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 6, 6, dtype=dtype)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

    rng = np.random.default_rng(11 + mesh.comm.rank)
    x, values = _from_points_data(rng, 100 + 10 * mesh.comm.rank, 2, dtype)
    num_inside = mesh.comm.allreduce(
        np.count_nonzero(np.all(x <= 1.0, axis=1)), op=MPI.SUM)

    p = leopart.Particles.from_points(mesh, tree, global_tree, x, values)
    _check_from_points(mesh, tree, global_tree, p, num_inside)
    assert len(np.unique(np.concatenate(
        mesh.comm.allgather(p.global_ids)))) == num_inside


def test_from_points_without_values():
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    x = np.random.default_rng(mesh.comm.rank).random((50, 2))
    p = leopart.Particles.from_points(mesh, tree, global_tree, x)
    assert mesh.comm.allreduce(p.num_particles, op=MPI.SUM) \
        == 50 * mesh.comm.size


def test_from_points_with_global_ids():
    """The points keep the IDs given, and particles added later are
    numbered from after the largest"""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    # Process 0 passes no points
    n = 20 * comm.rank if comm.size > 1 else 20
    x = np.random.default_rng(comm.rank).random((n, 2))
    ids = 1000 * comm.rank + 7 * np.arange(n, dtype=np.int64)[::-1]
    p = leopart.Particles.from_points(
        mesh, tree, global_tree, x, {"id": ids}, global_ids=ids)
    assert np.array_equal(p.global_ids, p.property("id").array)
    assert comm.allreduce(p.num_particles) == comm.allreduce(n)

    largest = comm.allreduce(int(ids.max(initial=-1)), op=MPI.MAX)
    added = p.add_particles(np.full((1, 2), 0.5), np.zeros(1, dtype=np.int32))
    assert p.global_ids[added[0]] == largest + 1 + comm.rank

    with pytest.raises(ValueError, match="global IDs and points differ"):
        leopart.Particles.from_points(
            mesh, tree, global_tree, x, global_ids=np.zeros(n + 1, np.int64))


def test_from_points_rejects_bad_values():
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    x = np.full((5, 2), 0.5)
    with pytest.raises(ValueError, match="must have shape"):
        leopart.Particles.from_points(
            mesh, tree, global_tree, x, {"u": np.zeros(4)})
    with pytest.raises(TypeError, match="C-contiguous array of dtype"):
        leopart.Particles.from_points(
            mesh, tree, global_tree, x, {"u": np.zeros(5, dtype=np.uint16)})
