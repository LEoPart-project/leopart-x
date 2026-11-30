# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Invariants that must hold however particles are stored.

These tests check only what a user can observe: which particles exist,
where they are, which cell holds them and what data they carry. They are
the safety net for changing the particle storage (ROADMAP.md, Phase 1),
so they must not depend on storage order or particle indices.

The helpers ``active_indices``, ``particle_cells``,
``cell_particle_lists`` and ``delete_cell_particles`` are the only code
here that touches the storage interface. Update them, not the tests, when
that interface changes.
"""

import itertools

from mpi4py import MPI

import numpy as np
import pytest

import basix
import dolfinx
import leopart.cpp as pyleopart

CELL_TYPES = [
    dolfinx.mesh.CellType.triangle,
    dolfinx.mesh.CellType.quadrilateral,
    dolfinx.mesh.CellType.tetrahedron,
    dolfinx.mesh.CellType.hexahedron,
]

# Geometry dtypes of the mesh, and so of the particles' positions
DTYPES = [np.float32, np.float64]

# Number of cells in each direction, chosen per topological dimension so
# that each test runs in a few seconds and still spans several ranks
NUM_CELLS = {2: 8, 3: 4}

# Distance in a cell's reference coordinates within which relocation,
# walking or searching bounding boxes, treats a point as inside the
# reference cell (walk::reference_tol)
REFERENCE_TOL = 1e-6

# Error of relocation's pull-back to reference coordinates, computed in
# the dtype of the mesh, against the float64 pull-back here: rounding in
# the inverse Jacobian and in the point relative to the cell, with
# reference coordinates of order one
PULL_BACK_ROUNDING = {dtype: 16 * np.finfo(dtype).eps for dtype in DTYPES}


def create_mesh(cell_type, n=None, dtype=np.float64):
    tdim = dolfinx.mesh.cell_dim(cell_type)
    if n is None:
        n = NUM_CELLS[tdim]
    if tdim == 2:
        return dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, cell_type=cell_type, dtype=dtype)
    return dolfinx.mesh.create_unit_cube(
        MPI.COMM_WORLD, n, n, n, cell_type=cell_type, dtype=dtype)


def assert_on_all_ranks(comm, local_ok, msg):
    """Assert a condition checked on each rank, failing on every rank
    together. If only one rank failed, the others would carry on into the
    next collective call and the test run would hang."""
    ok = comm.allgather(bool(local_ok))
    failed = [rank for rank, rank_ok in enumerate(ok) if not rank_ok]
    assert not failed, f"{msg} (failed on ranks {failed})"


def num_local_cells(mesh):
    return mesh.topology.index_map(mesh.topology.dim).size_local


def pad_to_3d(x):
    if x.shape[1] == 3:
        return x
    return np.c_[x, np.zeros((x.shape[0], 3 - x.shape[1]), dtype=x.dtype)]


def reference_distance(mesh, cells, x):
    """Largest signed distance, in reference coordinates, of each point
    beyond the facets of the reference cell, pulled back to the given
    local cell in float64. At most REFERENCE_TOL if relocation treats
    the point as inside the cell."""
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim
    cmap = mesh.geometry.cmaps[0]
    cmap64 = dolfinx.fem.coordinate_element(
        mesh.topology.cell_type, cmap.degree,
        basix.LagrangeVariant(cmap.variant), dtype=np.float64)
    dofmap = mesh.geometry.dofmaps[0]
    ctype = basix.CellType[mesh.topology.cell_type.name]
    normals = basix.cell.facet_outward_normals(ctype)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    vertices = basix.geometry(ctype)
    facet_vertex = vertices[[f[0] for f in basix.topology(ctype)[tdim - 1]]]
    offsets = np.sum(normals * facet_vertex, axis=1)

    x = np.asarray(x, dtype=np.float64)[:, :gdim]
    dist = np.empty(x.shape[0])
    for c in np.unique(cells):
        in_c = cells == c
        nodes = mesh.geometry.x[dofmap[c], :gdim].astype(np.float64)
        X = cmap64.pull_back(x[in_c] - nodes[0], nodes - nodes[0])
        dist[in_c] = np.max(X @ normals.T - offsets, axis=1)
    return dist


def active_indices(ptcls):
    """Process local indices of the particles that exist."""
    return np.arange(ptcls.num_particles(), dtype=np.int32)


def particle_cells(ptcls, pidxs):
    """Process local cell containing each of the given particles."""
    return np.asarray(ptcls.particle_to_cell(), dtype=np.int32)[pidxs]


def cell_particle_lists(ptcls):
    """Process local indices of the particles in each cell, as recorded
    by the cell offsets."""
    offsets = ptcls.cell_offsets()
    return [np.arange(offsets[c], offsets[c + 1])
            for c in range(len(offsets) - 1)]


def delete_cell_particles(ptcls, cell):
    """Delete every particle in a cell."""
    offsets = ptcls.cell_offsets()
    ptcls.delete_particles(
        np.arange(offsets[cell], offsets[cell + 1], dtype=np.int32))


def payload(gid):
    """Data a particle carries, recomputable from its global ID."""
    return np.c_[np.sin(gid), np.cos(3.0 * gid)]


def payload32(gid):
    """float32 data a particle carries, recomputable from its global ID."""
    return np.c_[np.sin(gid), np.cos(5.0 * gid), gid].astype(np.float32)


def int_payload(gid):
    """int32 data a particle carries, recomputable from its global ID."""
    return np.c_[gid % 7, gid % 11, -gid, gid].astype(np.int32)


def int8_payload(gid):
    """int8 data a particle carries, recomputable from its global ID."""
    return np.c_[gid % 3, gid % 5, gid % 128, -(gid % 129), gid % 2 - 1
                 ].astype(np.int8)


def create_tagged_particles(mesh, np_per_cell):
    """Fill the mesh with particles, each tagged with a global ID, its
    initial position and a payload derived from the ID.

    Returns the particles and the global number of particles.
    """
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    x = pad_to_3d(x)
    ptcls = pyleopart.Particles(mesh.comm, x, cells)

    comm = mesh.comm
    n_local = x.shape[0]
    # exscan is collective; its result is undefined (None) on rank 0
    offset = comm.exscan(n_local)
    if comm.rank == 0:
        offset = 0
    gid = np.arange(offset, offset + n_local, dtype=np.int64)

    # Fields of every value type and of several value sizes, so that
    # data sent to the wrong field cannot go unnoticed. x0 takes the
    # positions' dtype, the default.
    ptcls.add_field("gid", [1], np.int64)
    ptcls.add_field("x0", [3])
    ptcls.add_field("w", [2], np.float64)
    ptcls.add_field("w32", [3], np.float32)
    ptcls.add_field("iw", [4], np.int32)
    ptcls.add_field("i8", [5], np.int8)
    ptcls.field("gid").data()[:, 0] = gid
    ptcls.field("x0").data()[:] = x
    ptcls.field("w").data()[:] = payload(gid)
    ptcls.field("w32").data()[:] = payload32(gid)
    ptcls.field("iw").data()[:] = int_payload(gid)
    ptcls.field("i8").data()[:] = int8_payload(gid)

    return ptcls, comm.allreduce(n_local, op=MPI.SUM)


def small_step(x, gdim):
    """Move each particle by up to half a cell. The displacement vanishes
    on the boundary of the unit square or cube, and the map is monotone
    in each component, so particles stay inside the domain."""
    a = 0.5 / NUM_CELLS[gdim]
    y = x.copy()
    for i in range(gdim):
        j = (i + 1) % gdim
        y[:, i] += (a * 4.0 * x[:, i] * (1.0 - x[:, i])
                    * np.sin(2.0 * np.pi * x[:, j]))
    return y


def reflect(x, gdim):
    """Reflect particles through the centre of the domain, sending most
    of them across the mesh and to another rank."""
    y = x.copy()
    y[:, :gdim] = 1.0 - x[:, :gdim]
    return y


MOTIONS = {"small_step": small_step, "reflect": reflect}

# Relocation methods, which must give the same particles in cells that
# contain them: relocate walks from each particle's cell, falling back to
# relocate_bbox, a global bounding box search
RELOCATIONS = ["relocate", "relocate_bbox"]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_generated_particles_lie_in_their_cells(cell_type, dtype):
    mesh = create_mesh(cell_type, dtype=dtype)
    np_per_cell = 3
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)

    comm = mesh.comm
    n_cells = num_local_cells(mesh)
    assert_on_all_ranks(
        comm, x.shape == (n_cells * np_per_cell, mesh.geometry.dim),
        "Wrong number of generated particles")
    assert_on_all_ranks(
        comm, np.array_equal(np.bincount(cells, minlength=n_cells),
                             np.full(n_cells, np_per_cell)),
        "Particles not spread evenly over cells")

    h = 1.0 / NUM_CELLS[mesh.topology.dim]
    dist2 = dolfinx.geometry.squared_distance(
        mesh, mesh.topology.dim, cells, pad_to_3d(x))
    # In float32, a point near a facet may be rounded to just outside it
    rel_tol = {np.float32: 1e-6, np.float64: 1e-10}[dtype]
    assert_on_all_ranks(comm, np.all(dist2 < (rel_tol * h) ** 2),
                        "Generated particle outside its cell")


def check_tagged_particles(mesh, ptcls, n_global, expected_x):
    """Check particles made by create_tagged_particles after relocation
    onto ``mesh``. ``expected_x`` maps each particle's initial position
    to where it should now be."""
    comm = mesh.comm
    pidxs = active_indices(ptcls)
    gid = ptcls.field("gid").data()[pidxs, 0]
    x = ptcls.x().data()[pidxs]
    x0 = ptcls.field("x0").data()[pidxs]
    w = ptcls.field("w").data()[pidxs]
    w32 = ptcls.field("w32").data()[pidxs]
    iw = ptcls.field("iw").data()[pidxs]
    i8 = ptcls.field("i8").data()[pidxs]

    # Every particle exists exactly once across all ranks
    all_gid = np.sort(np.concatenate(comm.allgather(gid)))
    assert np.array_equal(all_gid, np.arange(n_global))

    # Each particle kept its global ID, which create_tagged_particles
    # numbered in the same order as the particles' own
    assert_on_all_ranks(
        comm, np.array_equal(ptcls.global_ids()[pidxs], gid),
        "Particle global ID changed by relocation")

    # Each particle kept its position and its data
    assert_on_all_ranks(
        comm, np.allclose(x, expected_x(x0), rtol=0.0, atol=1e-14),
        "Particle position changed by relocation")
    assert_on_all_ranks(
        comm, np.allclose(w, payload(gid), rtol=0.0, atol=1e-14),
        "Particle field data lost or mixed up by relocation")
    assert_on_all_ranks(
        comm, np.array_equal(w32, payload32(gid)),
        "Particle float32 field data lost or mixed up by relocation")
    assert_on_all_ranks(
        comm, np.array_equal(iw, int_payload(gid)),
        "Particle int32 field data lost or mixed up by relocation")
    assert_on_all_ranks(
        comm, np.array_equal(i8, int8_payload(gid)),
        "Particle int8 field data lost or mixed up by relocation")

    # Each particle is assigned to a local cell that contains it, up to
    # relocation's tolerance in the cell's reference coordinates, which
    # relocate and relocate_bbox share
    n_cells = num_local_cells(mesh)
    cells = particle_cells(ptcls, pidxs)
    in_range = np.all((cells >= 0) & (cells < n_cells))
    assert_on_all_ranks(comm, in_range,
                        "Particle assigned to a non-local cell")
    dist = reference_distance(mesh, cells, x) if in_range else 0.0
    tol = REFERENCE_TOL + PULL_BACK_ROUNDING[mesh.geometry.x.dtype.type]
    assert_on_all_ranks(comm, np.all(dist <= tol),
                        "Particle outside its assigned cell")

    # The cell to particle map lists exactly the particles in each cell,
    # and nothing for cells the mesh does not have
    lists = cell_particle_lists(ptcls)
    consistent = all(
        np.array_equal(np.sort(lists[c]) if c < len(lists) else [],
                       np.sort(pidxs[cells == c]))
        for c in range(n_cells))
    assert_on_all_ranks(comm, consistent,
                        "Cell to particle map disagrees with particle cells")
    stale = sum(len(ps) for ps in lists[n_cells:])
    assert_on_all_ranks(comm, stale == 0,
                        f"{stale} particles listed in cells beyond the mesh")


@pytest.mark.parametrize("relocation", RELOCATIONS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("motion", MOTIONS.keys())
@pytest.mark.parametrize("n_steps", [1, 3])
def test_relocation_conserves_particles(cell_type, motion, n_steps, dtype,
                                        relocation):
    mesh = create_mesh(cell_type, dtype=dtype)
    gdim = mesh.geometry.dim
    move = MOTIONS[motion]

    ptcls, n_global = create_tagged_particles(mesh, np_per_cell=4)

    for _ in range(n_steps):
        pidxs = active_indices(ptcls)
        x = ptcls.x().data()
        x[pidxs] = move(x[pidxs], gdim)
        getattr(ptcls, relocation)(mesh._cpp_object, pidxs)

    def expected_x(x0):
        for _ in range(n_steps):
            x0 = move(x0, gdim)
        return x0

    check_tagged_particles(mesh, ptcls, n_global, expected_x)


@pytest.mark.parametrize("relocation", RELOCATIONS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("refinement", [0.5, 2.0])
def test_relocation_onto_another_mesh(cell_type, refinement, dtype,
                                      relocation):
    # As when a mesh is adapted: the new mesh has a different number of
    # cells and a different partition. relocate walks from cells of the
    # old mesh, which are unrelated to the new one.
    mesh = create_mesh(cell_type, dtype=dtype)
    ptcls, n_global = create_tagged_particles(mesh, np_per_cell=4)

    n_new = round(NUM_CELLS[mesh.topology.dim] * refinement)
    new_mesh = create_mesh(cell_type, n_new, dtype=dtype)
    getattr(ptcls, relocation)(new_mesh._cpp_object, active_indices(ptcls))

    check_tagged_particles(new_mesh, ptcls, n_global, lambda x0: x0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_new_particles_start_with_zero_data(cell_type, dtype):
    # Particles added to refill a cell must not inherit the data of the
    # deleted particles whose storage they may take over
    mesh = create_mesh(cell_type, dtype=dtype)
    comm = mesh.comm
    np_per_cell = 4
    ptcls, n_global = create_tagged_particles(mesh, np_per_cell)
    ptcls.field("w").data()[:] = 7.0

    emptied_cell = 0
    delete_cell_particles(ptcls, emptied_cell)
    ptcls.generate_minimum_particles_per_cell(mesh._cpp_object, np_per_cell)

    pidxs = active_indices(ptcls)
    cells = particle_cells(ptcls, pidxs)
    w = ptcls.field("w").data()[pidxs]
    new = cells == emptied_cell
    assert_on_all_ranks(
        comm, np.count_nonzero(new) == np_per_cell,
        "Emptied cell not refilled")

    # New particles get new global IDs, following those already assigned
    # and not reusing the deleted particles' IDs
    gids = ptcls.global_ids()[pidxs]
    assert_on_all_ranks(
        comm, np.array_equal(gids[~new], ptcls.field("gid").data()[~new, 0]),
        "Existing particles' global IDs changed")
    new_gids = np.sort(np.concatenate(comm.allgather(gids[new])))
    assert np.array_equal(
        new_gids, np.arange(n_global, n_global + new_gids.size))
    # Exact comparisons: the data is zeroed or left untouched, not computed
    assert_on_all_ranks(
        comm, not np.any(w[new]),
        "New particles inherited data from deleted particles")
    assert_on_all_ranks(
        comm, np.array_equal(w[~new], np.full_like(w[~new], 7.0)),
        "Existing particles' data changed")


def polynomial(x, gdim, k, n_components):
    """A polynomial of total degree k with every monomial present. It lies
    in DG_k on simplices (P_k) and on tensor-product cells (Q_k)."""
    values = np.zeros((n_components, x.shape[1]))
    for comp in range(n_components):
        for exps in itertools.product(range(k + 1), repeat=gdim):
            if sum(exps) > k:
                continue
            coeff = 1.0 + 0.5 * comp + 0.25 * sum(
                (i + 1) * e for i, e in enumerate(exps))
            monomial = np.ones(x.shape[1])
            for i, e in enumerate(exps):
                monomial *= x[i] ** e
            values[comp] += coeff * monomial
    return values


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("shape", [(1,), (2,)])
def test_projection_reproduces_polynomials(cell_type, k, shape, dtype):
    mesh = create_mesh(cell_type, dtype=dtype)
    gdim = mesh.geometry.dim
    Q = dolfinx.fem.functionspace(mesh, ("DG", k, shape))

    def f(x):
        return polynomial(x, gdim, k, shape[0])

    u_exact = dolfinx.fem.Function(Q, dtype=dtype)
    u_exact.interpolate(f)

    # Twice as many particles as DoFs per cell, so that the local least
    # squares problem is overdetermined
    np_per_cell = 2 * Q.dofmap.dof_layout.num_dofs
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    ptcls = pyleopart.Particles(mesh.comm, pad_to_3d(x), cells)
    ptcls.add_field("v", list(shape))
    ptcls.field("v").data()[:] = f(ptcls.x().data().T).T

    u = dolfinx.fem.Function(Q, dtype=dtype)
    pyleopart.transfer_to_function(u._cpp_object, ptcls, ptcls.field("v"))
    u.x.scatter_forward()

    # In float32 the positions, the data and the result are rounded to
    # about 1e-7
    scale = max(1.0, np.max(np.abs(u_exact.x.array)))
    rel_tol = {np.float32: 1e-5, np.float64: 1e-10}[dtype]
    assert_on_all_ranks(
        mesh.comm,
        np.allclose(u.x.array, u_exact.x.array, rtol=0.0,
                    atol=rel_tol * scale),
        f"Projection does not reproduce a degree {k} polynomial")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("k", [1, 2])
def test_transfer_independent_of_particle_order(cell_type, k, dtype):
    mesh = create_mesh(cell_type, dtype=dtype)
    Q = dolfinx.fem.functionspace(mesh, ("DG", k))

    np_per_cell = 2 * Q.dofmap.dof_layout.num_dofs
    x, cells = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    x = pad_to_3d(x)

    # Same particles, given in a different order. Storage is sorted by
    # cell, so this changes the order of the particles within each cell.
    perm = np.random.default_rng(seed=0).permutation(x.shape[0])
    ptcls_a = pyleopart.Particles(mesh.comm, x, cells)
    ptcls_b = pyleopart.Particles(
        mesh.comm, np.ascontiguousarray(x[perm]), cells[perm])

    # Data not representable in the space, so that the projection is a
    # genuine least squares fit
    def g(x):
        return np.sin(3.0 * x[0]) * np.cos(2.0 * x[1]) + np.exp(x[2])

    u = {}
    for name, ptcls in (("a", ptcls_a), ("b", ptcls_b)):
        ptcls.add_field("v", [1])
        ptcls.field("v").data()[:, 0] = g(ptcls.x().data().T)
        u[name] = dolfinx.fem.Function(Q, dtype=dtype)
        pyleopart.transfer_to_function(
            u[name]._cpp_object, ptcls, ptcls.field("v"))

    # Storage order changes results only by rounding. The projection sums
    # over a cell's particles in storage order to assemble its least
    # squares system. Basis values, for the projection and for the
    # interpolation back below, can depend on the batch of points they
    # are tabulated in, with BLAS kernels such as OpenBLAS's AVX2 gemm.
    eps = np.finfo(dtype).eps
    if dtype == np.float64:
        # The system is assembled and solved in double precision, which
        # amplifies the rounding by its condition number: up to about
        # 5e-12, or 2e4 * eps, on hexahedra with k = 2. Interpolation
        # solves nothing, and differs by up to about eps.
        rtol_projection = 1e-9
        rtol_interpolation = 1e-12
    elif dtype == np.float32:
        # The system is still assembled and solved in double precision,
        # far below float32 resolution, but rounding the solution to
        # float32 can go either way, and float32 basis values depend on
        # the batch more: up to about 5 * eps for the projection, and
        # 2 * eps for the interpolation
        rtol_projection = 100 * eps
        rtol_interpolation = 100 * eps
    assert_on_all_ranks(
        mesh.comm,
        np.allclose(u["a"].x.array, u["b"].x.array, rtol=rtol_projection,
                    atol=1e-11),
        "Projection depends on particle storage order")

    # Interpolating back gives each particle the same value, whatever
    # its position in storage
    for ptcls in (ptcls_a, ptcls_b):
        ptcls.add_field("vh", [1])
        pyleopart.transfer_to_particles(
            ptcls, ptcls.field("vh"), u["a"]._cpp_object)
    # Match the particles of a and b by position
    order_a = np.lexsort(ptcls_a.x().data().T)
    order_b = np.lexsort(ptcls_b.x().data().T)
    assert np.array_equal(ptcls_a.x().data()[order_a],
                          ptcls_b.x().data()[order_b])
    vh_a = ptcls_a.field("vh").data()[order_a, 0]
    vh_b = ptcls_b.field("vh").data()[order_b, 0]
    assert_on_all_ranks(
        mesh.comm,
        np.allclose(vh_a, vh_b, rtol=rtol_interpolation, atol=1e-14),
        "Interpolation depends on particle storage order")
