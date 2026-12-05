# Copyright (c) 2023 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from containment import REFERENCE_TOL, containment_tol, reference_distance

import dolfinx
import leopart.cpp as pyleopart


def create_mesh(cell_type, dtype, n):
    mesh_fn = {
        2: dolfinx.mesh.create_unit_square,
        3: dolfinx.mesh.create_unit_cube
    }

    cell_dim = dolfinx.mesh.cell_dim(cell_type)
    return mesh_fn[cell_dim](MPI.COMM_WORLD, *[n] * cell_dim,
                             cell_type=cell_type, dtype=dtype)


CELL_TYPES = [dolfinx.mesh.CellType.triangle,
              dolfinx.mesh.CellType.quadrilateral,
              dolfinx.mesh.CellType.tetrahedron,
              dolfinx.mesh.CellType.hexahedron]


@pytest.mark.parametrize("relocation", ["relocate", "relocate_bbox"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_single_particle_per_process(cell_type, dtype, relocation):
    mesh = create_mesh(cell_type, dtype, 3)
    interval = np.array([0.0, 1.0])
    xp_pts = [interval] * mesh.geometry.dim
    if mesh.geometry.dim == 2:
        xp_pts = [*xp_pts, [0.0]]
    xp = np.array(np.meshgrid(*xp_pts), dtype=dtype).T.reshape((-1, 3))

    bad_cells = np.zeros(xp.shape[0], dtype=np.int32)
    ptcls = pyleopart.Particles(mesh.comm, xp, bad_cells)

    # Every particle starts in cell 0, which for relocate is where its
    # walk starts
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    getattr(ptcls, relocation)(
        mesh._cpp_object, tree, global_tree,
        np.arange(xp.shape[0], dtype=np.int32))

    num_expected = 4 if mesh.geometry.dim == 2 else 8
    num_expected *= mesh.comm.size
    global_num_valid_p = mesh.comm.allreduce(
        ptcls.num_particles(), op=MPI.SUM)
    assert global_num_valid_p == num_expected


def create_local_mesh(cell_type, dtype, n, origin=0.0):
    """A unit square or cube with its lowest corner at origin in every
    direction, on this process alone, so that walks cannot leave it
    through a process boundary"""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    corners = [[origin] * tdim, [origin + 1.0] * tdim]
    if tdim == 2:
        return dolfinx.mesh.create_rectangle(
            MPI.COMM_SELF, corners, [n, n], cell_type=cell_type,
            dtype=dtype)
    return dolfinx.mesh.create_box(
        MPI.COMM_SELF, corners, [n, n, n], cell_type=cell_type, dtype=dtype)


def step(num_cells):
    """Up to num_cells cell widths, vanishing on the boundary of the unit
    square or cube and monotone for up to one cell on the meshes here, so
    that particles stay in the domain"""
    def move(x, gdim, h):
        y = x.copy()
        for i in range(gdim):
            j = (i + 1) % gdim
            y[:, i] += (num_cells * h * 4.0 * x[:, i] * (1.0 - x[:, i])
                        * np.sin(2.0 * np.pi * x[:, j]))
        return y
    return move


def reflect(x, gdim, h):
    """Through the centre of the domain, across the whole mesh"""
    y = x.copy()
    y[:, :gdim] = 1.0 - x[:, :gdim]
    return y


def check_particles_in_their_cells(mesh, ptcls):
    """Each particle is in its cell, in the cell's reference coordinates
    and up to relocation's tolerance there"""
    cells = np.asarray(ptcls.particle_to_cell(), dtype=np.int32)
    dist = reference_distance(mesh, cells, ptcls.x().data())
    assert np.all(dist <= containment_tol(mesh))


@pytest.mark.parametrize("num_cells", [0.5, 1.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_walks_to_every_particle(cell_type, dtype, num_cells):
    # On one process every particle stays in the mesh, and a move of up
    # to a cell, as in a time step within the CFL limit, takes fewer
    # steps than the walk allows, so the walk finds every particle's cell
    # and none falls back to relocate_bbox
    n = 6
    mesh = create_local_mesh(cell_type, dtype, n)
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    num_particles = ptcls.num_particles()

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    xp = ptcls.x().data()
    xp[:] = step(num_cells)(xp, mesh.geometry.dim, 1.0 / n)
    assert ptcls.relocate(mesh._cpp_object, tree, global_tree) == 0
    assert ptcls.num_particles() == num_particles
    check_particles_in_their_cells(mesh, ptcls)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_walks_far_from_the_origin(cell_type, dtype):
    # Coordinates of about 100 on cells 1/6 wide. Rounding that scales
    # with the coordinates, rather than the cells, makes float32 walks
    # misjudge which side of a facet a particle is on.
    n, origin = 6, 100.0
    mesh = create_local_mesh(cell_type, dtype, n, origin)
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 20, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    num_particles = ptcls.num_particles()

    xp = ptcls.x().data()
    xp[:] = origin + step(1.0)(xp - dtype(origin), mesh.geometry.dim,
                               1.0 / n)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    assert ptcls.relocate(mesh._cpp_object, tree, global_tree) == 0
    assert ptcls.num_particles() == num_particles
    check_particles_in_their_cells(mesh, ptcls)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_falls_back_after_long_walks(cell_type, dtype):
    # Reflected across a mesh of 12 cells a side, particles away from the
    # centre move further than a walk is allowed to go, and are found by
    # relocate_bbox instead
    n = 12
    mesh = create_local_mesh(cell_type, dtype, n)
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 2, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    num_particles = ptcls.num_particles()

    xp = ptcls.x().data()
    xp[:] = reflect(xp, mesh.geometry.dim, 1.0 / n)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    assert ptcls.relocate(mesh._cpp_object, tree, global_tree) > 0
    assert ptcls.num_particles() == num_particles
    check_particles_in_their_cells(mesh, ptcls)


FIELD_DTYPES = [np.float64, np.float32, np.int8, np.int32, np.int64]


def all_ranks(comm, local_ok):
    """Whether a condition checked on each rank holds on every rank, so
    that all ranks pass or fail an assertion together, rather than some
    going on to the next collective call and hanging"""
    return comm.allreduce(bool(local_ok), op=MPI.LAND)


def field_values(ids, dtype):
    """Values of a field with two components, derived from the particles'
    global IDs, which fit in every field dtype"""
    return np.c_[ids % 100, ids % 7].astype(dtype)


@pytest.mark.parametrize("num_cells", [0.5, 1.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_hands_over_between_processes(cell_type, dtype, num_cells):
    # On a mesh with ghost cells, as DOLFINx creates by default, a
    # particle moving up to a cell into the cells of another process is
    # handed over to it through the ghost cells, with all its data, so
    # none falls back to relocate_bbox
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_mesh(cell_type, dtype, n)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    ids = np.asarray(ptcls.global_ids())
    for i, fdtype in enumerate(FIELD_DTYPES):
        ptcls.add_field(f"f{i}", [2], fdtype)
        ptcls.field(f"f{i}").data()[:] = field_values(ids, fdtype)
    ptcls.add_field("rank", [1], np.int32)
    ptcls.field("rank").data()[:] = comm.rank
    ids_before = np.sort(np.concatenate(comm.allgather(ids)))

    xp = ptcls.x().data()
    xp[:] = step(num_cells)(xp, mesh.geometry.dim, 1.0 / n)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    num_fallback = comm.allreduce(
        ptcls.relocate(mesh._cpp_object, tree, global_tree), op=MPI.SUM)
    assert num_fallback == 0

    ids = np.asarray(ptcls.global_ids())
    ids_after = np.sort(np.concatenate(comm.allgather(ids)))
    assert np.array_equal(ids_after, ids_before)
    assert all_ranks(comm, all(
        np.array_equal(ptcls.field(f"f{i}").data(), field_values(ids, fdtype))
        for i, fdtype in enumerate(FIELD_DTYPES)))

    cells = np.asarray(ptcls.particle_to_cell(), dtype=np.int32)
    xp = ptcls.x().data()
    if mesh.geometry.dim == 2:
        xp = np.c_[xp, np.zeros(xp.shape[0], dtype=xp.dtype)]
    dist2 = dolfinx.geometry.squared_distance(mesh, tdim, cells, xp)
    assert all_ranks(comm, np.all(dist2 < 1e-12))

    # Particles did change process, and were not just found locally
    num_moved = np.count_nonzero(ptcls.field("rank").data() != comm.rank)
    if comm.size > 1:
        assert comm.allreduce(num_moved, op=MPI.SUM) > 0


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_hands_over_and_falls_back_together(cell_type, dtype,
                                                     subset):
    # In the same call, half the particles move a cell, and are handed
    # over between processes, and half are reflected across the mesh,
    # further than a walk may go, and fall back to relocate_bbox. A
    # process that does both sets its failed particles aside while it
    # adds those handed over to it, which changes particle indices,
    # before relocate_bbox takes them. With a subset, the particles left
    # out are not moved, and stay where they are.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 16 if tdim == 2 else 8
    mesh = create_mesh(cell_type, dtype, n)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 2, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    ids = np.asarray(ptcls.global_ids())
    for i, fdtype in enumerate(FIELD_DTYPES):
        ptcls.add_field(f"f{i}", [2], fdtype)
        ptcls.field(f"f{i}").data()[:] = field_values(ids, fdtype)
    ptcls.add_field("rank", [1], np.int32)
    ptcls.field("rank").data()[:] = comm.rank
    ptcls.add_field("cell", [1], np.int32)
    ptcls.field("cell").data()[:, 0] = ptcls.particle_to_cell()
    ids_before = np.sort(np.concatenate(comm.allgather(ids)))

    idle = ids % 3 == 0 if subset else np.zeros(ids.shape, dtype=bool)
    far = (ids % 2 == 0) & ~idle
    near = (ids % 2 == 1) & ~idle
    xp = ptcls.x().data()
    xp[far] = reflect(xp[far], gdim, 1.0 / n)
    xp[near] = step(1.0)(xp[near], gdim, 1.0 / n)
    near_ids = ids[near]
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    if subset:
        num_fallback = ptcls.relocate(
            mesh._cpp_object, tree, global_tree,
            np.flatnonzero(~idle).astype(np.int32))
    else:
        num_fallback = ptcls.relocate(mesh._cpp_object, tree, global_tree)
    assert comm.allreduce(num_fallback, op=MPI.SUM) > 0

    ids = np.asarray(ptcls.global_ids())
    ids_after = np.sort(np.concatenate(comm.allgather(ids)))
    assert np.array_equal(ids_after, ids_before)
    assert all_ranks(comm, all(
        np.array_equal(ptcls.field(f"f{i}").data(), field_values(ids, fdtype))
        for i, fdtype in enumerate(FIELD_DTYPES)))

    cells = np.asarray(ptcls.particle_to_cell(), dtype=np.int32)
    xp = ptcls.x().data()
    if gdim == 2:
        xp = np.c_[xp, np.zeros(xp.shape[0], dtype=xp.dtype)]
    dist2 = dolfinx.geometry.squared_distance(mesh, tdim, cells, xp)
    assert all_ranks(comm, np.all(dist2 < 1e-12))

    if subset:
        idle = ids % 3 == 0
        stayed = ptcls.field("rank").data()[idle, 0] == comm.rank
        same_cell = cells[idle] == ptcls.field("cell").data()[idle, 0]
        assert all_ranks(comm, np.all(stayed) and np.all(same_cell))

    # Some process handed particles over and fell back in the same call.
    # Particles moving a cell are not lost, so those leaving a process
    # were handed over.
    if comm.size > 1:
        num_handed_over = np.setdiff1d(near_ids, ids).size
        assert comm.allreduce(int(num_fallback > 0 and num_handed_over > 0),
                              op=MPI.SUM) > 0


def test_relocate_warns_once_on_mesh_without_ghost_cells(capfd):
    # Without ghost cells, particles changing process cannot be handed
    # over, so fall back to relocate_bbox. They are still relocated.
    n = 8
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, ghost_mode=dolfinx.mesh.GhostMode.none)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    num_particles = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    num_fallback = 0
    for _ in range(2):
        xp = ptcls.x().data()
        xp[:] = step(1.0)(xp, mesh.geometry.dim, 1.0 / n)
        num_fallback += comm.allreduce(
            ptcls.relocate(mesh._cpp_object, tree, global_tree), op=MPI.SUM)
    assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) \
        == num_particles
    assert (num_fallback > 0) == (comm.size > 1)

    captured = capfd.readouterr()
    num_warnings = (captured.out + captured.err).count("has no ghost cells")
    expected = 1 if comm.size > 1 and comm.rank == 0 else 0
    assert all_ranks(comm, num_warnings == expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_keeps_particles_on_their_cells_vertices(cell_type, dtype):
    # A particle on a vertex lies on the boundary of its cell, where
    # rounding may put its reference coordinates just outside. The
    # tolerance keeps it in its cell, without a walk or a fallback.
    mesh = create_local_mesh(cell_type, dtype, 3)
    gdim = mesh.geometry.dim
    dofmap = mesh.geometry.dofmaps[0]
    x = mesh.geometry.x[dofmap.reshape(-1), :gdim]
    cells = np.repeat(np.arange(dofmap.shape[0], dtype=np.int32),
                      dofmap.shape[1])
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    ptcls.add_field("cell", [1], np.int32)
    ptcls.field("cell").data()[:, 0] = ptcls.particle_to_cell()

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    assert ptcls.relocate(mesh._cpp_object, tree, global_tree) == 0
    assert ptcls.num_particles() == cells.size
    assert np.array_equal(ptcls.particle_to_cell(),
                          ptcls.field("cell").data()[:, 0])


@pytest.mark.parametrize("off_plane", [0.5, 1e-9])
@pytest.mark.parametrize("relocation", ["relocate", "relocate_bbox"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_deletes_particles_leaving_the_mesh(cell_type, dtype,
                                                     relocation, off_plane):
    mesh = create_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 3, seed=1)
    if gdim == 2:
        # Positions padded to 3 components, so that some can leave the
        # plane of the mesh
        x = np.c_[x, np.zeros(x.shape[0], dtype=dtype)]
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    ptcls.add_field("leaves", [1], np.int8)

    # Every third particle leaves the mesh through the boundary. In 2D,
    # every fifth that stays leaves the plane instead, by however little:
    # a mesh in the plane z = 0 contains no point off it.
    xp = ptcls.x().data()
    leaves = np.arange(xp.shape[0]) % 3 == 0
    xp[leaves, 0] += 2.0
    if gdim == 2:
        lifted = ~leaves & (np.arange(xp.shape[0]) % 5 == 0)
        xp[lifted, 2] = off_plane
        leaves |= lifted
    ptcls.field("leaves").data()[:, 0] = leaves
    num_staying = mesh.comm.allreduce(np.count_nonzero(~leaves), op=MPI.SUM)

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    getattr(ptcls, relocation)(mesh._cpp_object, tree, global_tree)

    assert mesh.comm.allreduce(ptcls.num_particles(), op=MPI.SUM) \
        == num_staying
    assert not np.any(ptcls.field("leaves").data())


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("relocation", ["relocate", "relocate_bbox"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_tolerance_is_relative_to_cell_size(cell_type, dtype,
                                                     relocation, scale):
    # Particles just outside the boundary x = 0 are kept, in the cell
    # next to it, if they are within the tolerance of the cell in its
    # reference coordinates, and deleted if they are beyond it, whatever
    # the scale of the mesh and on any number of processes. relocate's
    # walk and relocate_bbox, on one process or several, test
    # containment alike, with a tolerance of 1e-6 relative to the cell's
    # size. An absolute tolerance would keep both kinds of particle on a
    # small mesh and delete both on a large one.
    n = 4
    mesh = create_mesh(cell_type, dtype, n)
    mesh.geometry.x[:] *= scale
    gdim, tdim = mesh.geometry.dim, mesh.topology.dim
    comm = mesh.comm

    # Points on the boundary x = 0, inside a facet of one cell: away from
    # the cells' other facets, and from the diagonals splitting the
    # boundary squares of the triangles and tetrahedra
    tangential = np.array(np.meshgrid(*[[0.3, 0.7], [0.35, 0.65]][:gdim - 1]))
    on_boundary = np.zeros((tangential[0].size, 3), dtype=dtype)
    on_boundary[:, 1:gdim] = scale * tangential.reshape((gdim - 1, -1)).T

    # Distances outside x = 0 at which each point is just within and just
    # beyond the tolerance in the reference coordinates of its cell,
    # allowing for float32 rounding in relocation's pull-back. They are
    # found on the process owning the cell. The cells are affine, so the
    # distance in reference coordinates is linear in the distance in x.
    factors = {np.float32: [0.25, 4.0], np.float64: [0.99, 1.01]}[dtype]
    num_owned = mesh.topology.index_map(tdim).size_local
    tree = dolfinx.geometry.bb_tree(
        mesh, tdim, entities=np.arange(num_owned, dtype=np.int32))
    cells = dolfinx.geometry.compute_colliding_cells(
        mesh, dolfinx.geometry.compute_collisions_points(tree, on_boundary),
        on_boundary)
    depths = np.zeros((on_boundary.shape[0], 2))
    num_found = np.zeros(on_boundary.shape[0], dtype=np.int32)
    probe = 1e-3 * scale / n
    for i in range(on_boundary.shape[0]):
        if len(cells.links(i)) == 0:
            continue
        num_found[i] = len(cells.links(i))
        x = np.repeat(on_boundary[[i]].astype(np.float64), 2, axis=0)
        x[1, 0] = -probe
        d0, d1 = reference_distance(mesh, cells.links(i)[[0, 0]], x)
        depths[i] = (np.array(factors) * REFERENCE_TOL - d0) * probe / (d1 - d0)
    num_found = comm.allreduce(num_found, op=MPI.SUM)
    assert np.all(num_found == 1)
    depths = comm.allreduce(depths, op=MPI.SUM)

    xp = np.vstack([on_boundary, on_boundary])[:, :gdim]
    xp[:, 0] = -depths.T.ravel()
    kept = np.repeat([1, 0], on_boundary.shape[0]).astype(np.int8)
    if comm.rank != 0:
        xp, kept = xp[:0], kept[:0]
    ptcls = pyleopart.Particles(comm, np.ascontiguousarray(xp),
                                np.zeros(xp.shape[0], dtype=np.int32))
    ptcls.add_field("kept", [1], np.int8)
    ptcls.field("kept").data()[:, 0] = kept

    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    getattr(ptcls, relocation)(mesh._cpp_object, tree, global_tree)

    num_kept = comm.allreduce(ptcls.num_particles(), op=MPI.SUM)
    assert num_kept == on_boundary.shape[0]
    assert all_ranks(comm, np.all(ptcls.field("kept").data() == 1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_rejects_manifold_mesh(dtype):
    # Triangles in 3D: a point off the surface may have reference
    # coordinates inside a cell, so relocate and the rk calling it
    # raise, and the caller uses relocate_bbox
    import basix.ufl
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                  [1.0, 1.0, 1.0]], dtype=dtype)
    cells = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    element = basix.ufl.element("Lagrange", "triangle", 1, shape=(3,),
                                dtype=dtype)
    if MPI.COMM_WORLD.rank != 0:
        x, cells = np.empty((0, 3), dtype=dtype), np.empty((0, 3), np.int64)
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells, element, x)

    # A point in the first triangle, and one below it, outside every
    # cell's bounding box, but with the first point's reference
    # coordinates
    xp = np.array([[0.25, 0.25, 0.0], [0.25, 0.25, -0.5]], dtype=dtype)
    ptcls = pyleopart.Particles(mesh.comm, xp, np.zeros(2, dtype=np.int32))
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    pidxs = np.arange(ptcls.num_particles(), dtype=np.int32)
    with pytest.raises(ValueError, match="relocate_bbox"):
        ptcls.relocate(mesh._cpp_object, tree, global_tree)
    with pytest.raises(ValueError, match="relocate_bbox"):
        ptcls.relocate(mesh._cpp_object, tree, global_tree, pidxs)
    assert ptcls.num_particles() == 2

    ptcls.relocate_bbox(mesh._cpp_object, tree, global_tree)
    assert mesh.comm.allreduce(ptcls.num_particles(), op=MPI.SUM) \
        == mesh.comm.size

    # rk relocating with relocate raises too; with a callback it takes
    # relocate_bbox
    tableau = pyleopart.tableaus.order1.forward_euler()
    tableau.check_and_create_fields(ptcls)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    with pytest.raises(ValueError, match="relocate_bbox"):
        pyleopart.rk(mesh._cpp_object, tree, global_tree, ptcls, tableau,
                     lambda t: u._cpp_object, 0.0, 0.0)
    pyleopart.rk(
        ptcls, tableau, lambda t: u._cpp_object,
        lambda p: p.relocate_bbox(mesh._cpp_object, tree, global_tree),
        0.0, 0.0)
    assert mesh.comm.allreduce(ptcls.num_particles(), op=MPI.SUM) \
        == mesh.comm.size


def timer_count(name):
    """Number of times this process has run a C++ timer section"""
    try:
        return dolfinx.common.timing(name)[0]
    except RuntimeError:
        return 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_create_relocation_trees(cell_type, dtype):
    # The tree has a box for each owned cell, and none for ghost cells,
    # padded by containment_padding, exactly as DOLFINx builds it when
    # given those cells and that padding; the global tree is created from
    # it, with a box for each process
    mesh = create_mesh(cell_type, dtype, 4)
    tdim = mesh.topology.dim
    num_owned = mesh.topology.index_map(tdim).size_local
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)

    expected = dolfinx.geometry.bb_tree(
        mesh, tdim, padding=pyleopart.containment_padding(mesh._cpp_object),
        entities=np.arange(num_owned, dtype=np.int32))
    assert tree.num_bboxes == 2 * num_owned - 1
    assert np.array_equal(tree.bbox_coordinates,
                          expected._cpp_object.bbox_coordinates)
    assert global_tree.num_bboxes == 2 * mesh.comm.size - 1
    assert np.array_equal(
        global_tree.bbox_coordinates,
        expected.create_global_tree(mesh.comm)._cpp_object.bbox_coordinates)


NEIGHBOURHOOD = "leopart::Particles::relocate_bbox neighbourhood"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_bbox_keeps_its_communicator(dtype):
    # On several processes, relocate_bbox builds the communicator it
    # sends particles on once, and keeps it while each process sends only
    # to its neighbours in it
    n = 8
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, dtype, n)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 2, seed=1)
    ptcls = pyleopart.Particles(comm, x, cells)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)

    def builds():
        before = timer_count(NEIGHBOURHOOD)
        ptcls.relocate_bbox(mesh._cpp_object, tree, global_tree)
        return timer_count(NEIGHBOURHOOD) - before

    assert builds() == int(comm.size > 1)

    # The particles were generated in their cells, so are sent to the
    # same processes again
    assert builds() == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_bbox_communicator_gains_processes_until_dropped(dtype):
    # A communicator rebuilt because a process sent outside it keeps the
    # processes it had, so sending to those again does not rebuild it.
    # drop_search_neighbourhood forgets them.
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, dtype, 16)
    comm = mesh.comm
    if comm.size == 1:
        pytest.skip("One process has no communicator to keep")
    tdim = mesh.topology.dim
    gdim = mesh.geometry.dim
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)

    # Two points, the same on every process, neither of whose candidate
    # processes include all of the other's
    num_owned = mesh.topology.index_map(tdim).size_local
    midpoints = np.concatenate(comm.allgather(dolfinx.mesh.compute_midpoints(
        mesh, tdim, np.arange(num_owned, dtype=np.int32))))
    candidates = dolfinx.cpp.geometry.compute_collisions_points(
        global_tree, midpoints)
    point_of = {}
    for i in range(len(midpoints)):
        point_of.setdefault(frozenset(candidates.links(i).tolist()),
                            midpoints[i, :gdim])
    sets = next(((a, b) for a in point_of for b in point_of
                 if not a <= b and not b <= a), None)
    if sets is None:
        pytest.skip("No two points with differing candidate processes")
    points = [point_of[a] for a in sets]

    ptcls = pyleopart.Particles(comm, np.empty((0, gdim), dtype=dtype),
                                np.empty(0, dtype=np.int32))

    def builds(point):
        # Send one particle from process 0 to the candidates of point
        ptcls.delete_particles(
            np.arange(ptcls.num_particles(), dtype=np.int32))
        num_new = int(comm.rank == 0)
        ptcls.add_particles(
            np.tile(point, (num_new, 1)).astype(dtype),
            np.zeros(num_new, dtype=np.int32))
        before = timer_count(NEIGHBOURHOOD)
        ptcls.relocate_bbox(mesh._cpp_object, tree, global_tree)
        assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) == 1
        return timer_count(NEIGHBOURHOOD) - before

    assert builds(points[0]) == 1
    assert builds(points[1]) == 1
    assert builds(points[0]) == 0
    assert builds(points[1]) == 0

    ptcls.drop_search_neighbourhood()
    assert builds(points[0]) == 1
    assert builds(points[1]) == 1

    # Dropped on process 0 alone, the other processes still have it as a
    # neighbour, so it has them again when the communicator is rebuilt,
    # and has forgotten only itself
    if comm.rank == 0:
        ptcls.drop_search_neighbourhood()
    assert builds(points[0]) == 1
    assert builds(points[1]) == int(0 in sets[1] and 0 not in sets[0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_bbox_searches_the_trees_it_is_given(cell_type, dtype):
    # Trees are of the mesh as it was when built, and relocate_bbox
    # searches them as given. After the mesh moves, a particle where the
    # mesh now is lies outside the old trees, so is deleted, and is found
    # with trees built for the moved mesh.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_mesh(cell_type, dtype, n)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    old_trees = pyleopart.create_relocation_trees(mesh._cpp_object)
    mesh.geometry.x[:, 0] += 2.0
    new_trees = pyleopart.create_relocation_trees(mesh._cpp_object)

    point = np.full(gdim, 0.5)
    point[0] = 2.5
    last = comm.rank == comm.size - 1
    for trees, num_found in [(old_trees, 0), (new_trees, 1)]:
        ptcls = pyleopart.Particles(
            comm, np.array([point] if last else np.empty((0, gdim)),
                           dtype=dtype),
            np.zeros(int(last), dtype=np.int32))
        ptcls.relocate_bbox(mesh._cpp_object, *trees)
        assert comm.allreduce(ptcls.num_particles(), op=MPI.SUM) \
            == num_found
        check_particles_in_their_cells(mesh, ptcls)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_relocate_bbox_sends_particles_with_their_data(cell_type, dtype):
    # Particles are sent, with all their data, to processes the kept
    # communicator does and does not reach: first none, as the particles
    # are added after the first search, then everywhere, then only near
    # one corner, where they are sent to fewer processes, then
    # everywhere again
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 8 if tdim == 2 else 4
    mesh = create_mesh(cell_type, dtype, n)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    ptcls = pyleopart.Particles(comm, np.empty((0, gdim), dtype=dtype),
                                np.empty(0, dtype=np.int32))
    for i, fdtype in enumerate(FIELD_DTYPES):
        ptcls.add_field(f"f{i}", [2], fdtype)
    tree, global_tree = pyleopart.create_relocation_trees(mesh._cpp_object)
    ptcls.relocate_bbox(mesh._cpp_object, tree, global_tree)

    rng = np.random.default_rng(comm.rank)
    num_new = 50
    ptcls.add_particles(rng.random((num_new, gdim)).astype(dtype),
                        np.zeros(num_new, dtype=np.int32))
    ids = np.asarray(ptcls.global_ids())
    for i, fdtype in enumerate(FIELD_DTYPES):
        ptcls.field(f"f{i}").data()[:] = field_values(ids, fdtype)
    ids_before = np.sort(np.concatenate(comm.allgather(ids)))

    def relocate_and_check():
        ptcls.relocate_bbox(mesh._cpp_object, tree, global_tree)
        ids = np.asarray(ptcls.global_ids())
        ids_after = np.sort(np.concatenate(comm.allgather(ids)))
        assert np.array_equal(ids_after, ids_before)
        assert all_ranks(comm, all(
            np.array_equal(ptcls.field(f"f{i}").data(),
                           field_values(ids, fdtype))
            for i, fdtype in enumerate(FIELD_DTYPES)))
        check_particles_in_their_cells(mesh, ptcls)

    relocate_and_check()
    for extent in [0.2, 1.0]:
        xp = ptcls.x().data()
        xp[:] = extent * rng.random(xp.shape)
        relocate_and_check()


SIMPLEX_TYPES = [dolfinx.mesh.CellType.triangle,
                 dolfinx.mesh.CellType.tetrahedron]


def refine(mesh, uniform):
    """Refine a mesh, uniformly or in every third owned cell, with
    DOLFINx's default partitioner. Returns the refined mesh, the parent
    cell refinement returns, and the parent of each owned cell of the
    refined mesh."""
    tdim = mesh.topology.dim
    mesh.topology.create_entities(1)
    edges = None
    if not uniform:
        mesh.topology.create_connectivity(tdim, 1)
        marked = np.arange(0, mesh.topology.index_map(tdim).size_local, 3,
                           dtype=np.int32)
        edges = dolfinx.mesh.compute_incident_entities(
            mesh.topology, marked, tdim, 1)
    mesh1, parent_cell, _ = dolfinx.mesh.refine(mesh, edges)
    # Refinement numbers its cells in order of process; the mesh reorders
    # them, keeping that number as the original index
    num_owned = mesh1.topology.index_map(tdim).size_local
    first = mesh.comm.exscan(len(parent_cell)) or 0
    original = np.asarray(mesh1.topology.original_cell_index)[:num_owned]
    return mesh1, parent_cell, parent_cell[original - first]


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("ghost_mode", [dolfinx.mesh.GhostMode.none,
                                        dolfinx.mesh.GhostMode.shared_facet])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", SIMPLEX_TYPES)
def test_relocate_refined_moves_particles_into_child_cells(
        cell_type, dtype, ghost_mode, uniform):
    # Each particle stays on its process, with all its data, and goes to
    # a child of its cell that contains it. Relocation on the refined
    # mesh then works as on any other.
    tdim = dolfinx.mesh.cell_dim(cell_type)
    n = 6 if tdim == 2 else 3
    mesh_fn = {2: dolfinx.mesh.create_unit_square,
               3: dolfinx.mesh.create_unit_cube}[tdim]
    mesh = mesh_fn(MPI.COMM_WORLD, *[n] * tdim, cell_type=cell_type,
                   dtype=dtype, ghost_mode=ghost_mode)
    comm = mesh.comm
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, 5, seed=comm.rank)
    ptcls = pyleopart.Particles(comm, x, cells)
    for i, fdtype in enumerate(FIELD_DTYPES):
        ptcls.add_field(f"f{i}", [2], fdtype)
    ids = np.asarray(ptcls.global_ids()).copy()
    for i, fdtype in enumerate(FIELD_DTYPES):
        ptcls.field(f"f{i}").data()[:] = field_values(ids, fdtype)
    cell_of_id = dict(zip(ids, np.asarray(ptcls.particle_to_cell())))
    x_of_id = dict(zip(ids, ptcls.x().data().copy()))

    mesh1, parent_cell, parent = refine(mesh, uniform)
    ptcls.relocate_refined(mesh1._cpp_object, parent_cell)

    ids1 = np.asarray(ptcls.global_ids())
    cells1 = np.asarray(ptcls.particle_to_cell())
    assert all_ranks(comm, np.array_equal(np.sort(ids1), np.sort(ids)))
    assert all_ranks(comm, all(
        np.array_equal(ptcls.field(f"f{i}").data(), field_values(ids1, fdtype))
        for i, fdtype in enumerate(FIELD_DTYPES)))
    assert all_ranks(comm, np.array_equal(
        ptcls.x().data(), np.array([x_of_id[i] for i in ids1]).reshape(
            ptcls.x().data().shape)))
    assert all_ranks(comm, np.array_equal(
        parent[cells1], [cell_of_id[i] for i in ids1]))
    assert all_ranks(comm, ptcls.num_cells()
                     == mesh1.topology.index_map(tdim).size_local)
    check_particles_in_their_cells(mesh1, ptcls)

    tree, global_tree = pyleopart.create_relocation_trees(mesh1._cpp_object)
    assert ptcls.relocate(mesh1._cpp_object, tree, global_tree) == 0
    assert all_ranks(comm, np.array_equal(
        np.asarray(ptcls.particle_to_cell()), cells1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", SIMPLEX_TYPES)
def test_relocate_refined_keeps_particles_on_child_boundaries(cell_type,
                                                              dtype):
    # Particles on the vertices of their cells, which are on the
    # boundaries of children, and pushed just beyond them, where a
    # parent's tolerance may accept a point that is in none of its
    # children, are kept, each in the first child containing it or else
    # the child it is least far outside
    tdim = dolfinx.mesh.cell_dim(cell_type)
    mesh = create_local_mesh(cell_type, dtype, 3)
    num_cells = mesh.topology.index_map(tdim).size_local
    dofmap = mesh.geometry.dofmaps[0][:num_cells]
    nodes = mesh.geometry.x[dofmap, :tdim].astype(np.float64)
    centroids = nodes.mean(axis=1, keepdims=True)
    h = 1.0 / 3
    xs, cells = [], []
    for push in [0.0, 1e-7, 2e-6, 1e-5]:
        xs.append((nodes + push * h * (nodes - centroids)).reshape(-1, tdim))
        cells.append(np.repeat(np.arange(num_cells, dtype=np.int32),
                               tdim + 1))
    x = np.concatenate(xs).astype(dtype)
    cells = np.concatenate(cells)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)
    ids = np.asarray(ptcls.global_ids()).copy()
    cell_of_id = np.asarray(ptcls.particle_to_cell()).copy()[np.argsort(ids)]

    mesh1, parent_cell, parent = refine(mesh, uniform=True)
    ptcls.relocate_refined(mesh1._cpp_object, parent_cell)

    ids1 = np.asarray(ptcls.global_ids())
    assert np.array_equal(np.sort(ids1), np.sort(ids))
    cells1 = np.asarray(ptcls.particle_to_cell())
    assert np.array_equal(parent[cells1], cell_of_id[ids1 - ids.min()])

    xp = ptcls.x().data()
    assigned = reference_distance(mesh1, cells1, xp)
    least = np.full(len(cells1), np.inf)
    for child in range(len(parent)):
        mine = parent[cells1] == parent[child]
        if np.any(mine):
            least[mine] = np.minimum(
                least[mine],
                reference_distance(mesh1, np.full(mine.sum(), child),
                                   xp[mine]))
    rounding = containment_tol(mesh1) - REFERENCE_TOL
    assert np.all(assigned <= np.maximum(least, REFERENCE_TOL) + rounding)
    # Some particles are in no child, so the last branch is tested
    assert np.any(least > REFERENCE_TOL)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relocate_refined_on_manifold_mesh(dtype):
    # Triangles in 3D, which the reference test does not apply to: each
    # particle goes to the child nearest it
    import basix.ufl
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                  [1.0, 1.0, 1.0]], dtype=dtype)
    cells = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    element = basix.ufl.element("Lagrange", "triangle", 1, shape=(3,),
                                dtype=dtype)
    if MPI.COMM_WORLD.rank != 0:
        x, cells = np.empty((0, 3), dtype=dtype), np.empty((0, 3), np.int64)
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells, element, x)

    num_cells = mesh.topology.index_map(2).size_local
    xp = dolfinx.mesh.compute_midpoints(
        mesh, 2, np.arange(num_cells, dtype=np.int32)).astype(dtype)
    ptcls = pyleopart.Particles(mesh.comm, xp,
                                np.arange(num_cells, dtype=np.int32))
    mesh1, parent_cell, _ = refine(mesh, uniform=True)
    ptcls.relocate_refined(mesh1._cpp_object, parent_cell)

    assert ptcls.num_particles() == num_cells
    cells1 = np.asarray(ptcls.particle_to_cell())
    x1 = ptcls.x().data()
    dist = dolfinx.geometry.squared_distance(mesh1, 2, cells1, x1)
    assert np.all(dist <= 1e-12)
