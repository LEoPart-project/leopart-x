# Copyright (c) 2023-2026 Nathan Sime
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


def create_mesh(cell_type, dtype, n):
    mesh_fn = {
        2: dolfinx.mesh.create_unit_square,
        3: dolfinx.mesh.create_unit_cube
    }

    cell_dim = dolfinx.mesh.cell_dim(cell_type)
    return mesh_fn[cell_dim](MPI.COMM_WORLD, *[n] * cell_dim,
                             cell_type=cell_type, dtype=dtype)


def eval_at_particles(f, p):
    """The function at the particles' positions, evaluated by DOLFINx
    point by point."""
    x = p.x.array
    x3 = np.zeros((x.shape[0], 3), dtype=x.dtype)
    x3[:, :x.shape[1]] = x
    return f.eval(x3, p.particle_to_cell)


FAR_ORIGIN = 100.0


def mesh_far_from_the_origin(cell_type, dtype):
    """A unit square or cube of cells 1/6 wide with its corner at
    coordinates of 100. A pull-back whose rounding scales with the
    coordinates, rather than the cells, loses two digits of each
    particle's reference coordinates in float32."""
    n = 6
    tdim = dolfinx.mesh.cell_dim(cell_type)
    corners = [[FAR_ORIGIN] * tdim, [FAR_ORIGIN + 1.0] * tdim]
    create = {2: dolfinx.mesh.create_rectangle, 3: dolfinx.mesh.create_box}
    return create[tdim](MPI.COMM_WORLD, corners, [n] * tdim,
                        cell_type=cell_type, dtype=dtype)


def linear_far_from_the_origin(x, tdim):
    """Linear in the first tdim components of the position relative to
    the corner of mesh_far_from_the_origin, which is exact in float64
    for positions and nodes of either dtype."""
    return sum((j + 1) * (x[:, j].astype(np.float64) - FAR_ORIGIN)
               for j in range(tdim))


def dg1_dofs_far_from_the_origin(Q):
    """The DoFs of linear_far_from_the_origin in the DG1 space Q, and
    the owned DoFs. The DoFs of DG1 are its values at the cell's
    vertices, in the order of the cell's geometry nodes. Interpolating
    instead would round the DoFs' coordinates at the scale of the
    coordinates."""
    mesh = Q.mesh
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local
    dofs = Q.dofmap.list[:num_cells]
    nodes = mesh.geometry.dofmaps[0][:num_cells]
    values = np.zeros(
        Q.dofmap.index_map.size_local + Q.dofmap.index_map.num_ghosts)
    values[dofs] = linear_far_from_the_origin(
        mesh.geometry.x[nodes].reshape(-1, 3), tdim).reshape(dofs.shape)
    return values, np.unique(dofs)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("shape", [(1,), (2,)])
def test_find_deficient_cells(k, dtype, cell_type, shape):
    mesh = create_mesh(cell_type, dtype, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", k, shape))

    npart = Q.dofmap.dof_layout.num_dofs
    x, c = leopart.generation.mesh_fill(mesh, npart, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    ptcls = leopart.Particles(mesh.comm, x, c)

    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cells_to_cull = [0, num_cells - 1]
    assert cells_to_cull[0] != cells_to_cull[1]

    num_to_delete = 1
    for c in cells_to_cull:
        offsets = ptcls.cell_offsets
        np_cell = offsets[c + 1] - offsets[c]
        ptcls.delete_particles(
            np.arange(offsets[c], offsets[c] + num_to_delete,
                      dtype=np.int32))
        offsets = ptcls.cell_offsets
        assert offsets[c + 1] - offsets[c] == np_cell - num_to_delete

    u = dolfinx.fem.Function(Q, dtype=dtype)
    deficient_cells = leopart.balance.find_deficient_cells(u, ptcls)

    cells_to_cull = np.sort(np.array(cells_to_cull, dtype=np.int32))
    deficient_cells = np.sort(np.array(deficient_cells, dtype=np.int32))

    assert np.all(cells_to_cull == deficient_cells)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("shape", [(1,), (2,)])
def test_transfer_to_particles(k, dtype, cell_type, shape):
    mesh = create_mesh(cell_type, dtype, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", k, shape))

    npart = Q.dofmap.dof_layout.num_dofs
    x, c = leopart.generation.mesh_fill(mesh, npart, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(mesh.comm, x, c)

    # Function is exactly represented in FE space
    def sq_val(x):
        return np.stack([x[i] ** k for i in range(shape[0])])

    u = dolfinx.fem.Function(Q, dtype=dtype)
    u.interpolate(sq_val)
    u.x.scatter_forward()

    p.add_property("v", shape)
    v = p.property("v")

    # Transfer from function to particles
    leopart.transfer.transfer_to_particles(p, v, u)

    expected = sq_val(p.x.array.T).T
    assert np.all(
        np.isclose(v.array, expected,
                   rtol=np.finfo(dtype).eps * 1e2, atol=np.finfo(dtype).eps))


def deformed_mesh(cell_type, dtype, n):
    """A unit square or cube with its nodes moved smoothly, so that the
    Jacobian varies over each quadrilateral or hexahedron."""
    mesh = create_mesh(cell_type, dtype, n)
    tdim = mesh.topology.dim
    x = mesh.geometry.x
    x0 = x.copy()
    for j in range(tdim):
        x[:, j] += 0.03 * np.sin(2.0 * np.pi * x0[:, (j + 1) % tdim])
    return mesh


ELEMENTS = {
    "P3": ("Lagrange", 3, {}),
    "P2 vector": ("Lagrange", 2, {"shape": "vector"}),
    "DG1 tensor": ("DG", 1, {"shape": "tensor"}),
    "P1 symmetric tensor": ("Lagrange", 1,
                            {"shape": "tensor", "symmetry": True}),
    "RT1": ("RT", 1, {}),
    "RT2": ("RT", 2, {}),
    "N1curl1": ("N1curl", 1, {}),
    "N1curl2": ("N1curl", 2, {}),
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("element", ELEMENTS)
def test_transfer_to_particles_matches_eval(element, cell_type, dtype):
    # Blocked, symmetric and vector-valued bases, the last pushed
    # forward and with DoFs oriented cell by cell, against DOLFINx's
    # evaluation point by point
    mesh = deformed_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    family, degree, kwargs = ELEMENTS[element]
    shape = {"vector": (gdim,), "tensor": (gdim, gdim)}.get(
        kwargs.get("shape"))
    Q = dolfinx.fem.functionspace(mesh, basix.ufl.element(
        family, mesh.basix_cell(), degree, dtype=dtype,
        **{**kwargs, "shape": shape}))

    u = dolfinx.fem.Function(Q, dtype=dtype)
    rng = np.random.default_rng(1 + mesh.comm.rank)
    u.x.array[:] = rng.uniform(-1.0, 1.0, u.x.array.shape)
    u.x.scatter_forward()

    x, c = leopart.generation.mesh_fill(mesh, 7, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", list(Q.value_shape) or [1])
    leopart.transfer.transfer_to_particles(p, p.property("v"), u)

    expected = eval_at_particles(u, p)
    v = p.property("v").array.reshape(expected.shape)
    assert np.allclose(
        v, expected, rtol=0.0,
        atol=1000 * np.finfo(dtype).eps * max(1.0, np.abs(expected).max()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("element", ELEMENTS)
def test_accumulate_to_particles_combines_property_and_function(
        element, cell_type, dtype):
    # a v + b u(x_p) against the two formed apart, with a property of one
    # component more than the function has, which is scaled by a alone
    mesh = deformed_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    family, degree, kwargs = ELEMENTS[element]
    shape = {"vector": (gdim,), "tensor": (gdim, gdim)}.get(
        kwargs.get("shape"))
    Q = dolfinx.fem.functionspace(mesh, basix.ufl.element(
        family, mesh.basix_cell(), degree, dtype=dtype,
        **{**kwargs, "shape": shape}))

    u = dolfinx.fem.Function(Q, dtype=dtype)
    rng = np.random.default_rng(1 + mesh.comm.rank)
    u.x.array[:] = rng.uniform(-1.0, 1.0, u.x.array.shape)
    u.x.scatter_forward()

    x, c = leopart.generation.mesh_fill(mesh, 7, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    value_size = int(np.prod(Q.value_shape, dtype=int))
    p.add_property("u", [value_size + 1])
    p.add_property("v", [value_size + 1])
    leopart.transfer.transfer_to_particles(p, p.property("u"), u)
    u_p = p.property("u").array.copy()
    v0 = rng.uniform(-1.0, 1.0, u_p.shape).astype(dtype)
    atol = 100 * np.finfo(dtype).eps * max(1.0, np.abs(u_p).max())

    a, b = 0.75, -2.5
    p.property("v").array[:] = v0
    leopart.transfer.accumulate_to_particles(p, p.property("v"), a, b, u)
    assert np.allclose(p.property("v").array, a * v0 + b * u_p,
                       rtol=0.0, atol=atol)
    assert np.array_equal(p.property("v").array[:, -1], dtype(a) * v0[:, -1])

    # A property scaled by zero is not read
    p.property("v").array[:] = np.nan
    leopart.transfer.accumulate_to_particles(p, p.property("v"), 0.0, b, u)
    assert np.allclose(p.property("v").array, b * u_p, rtol=0.0, atol=atol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_transfer_to_particles_far_from_the_origin(dtype, cell_type):
    mesh = mesh_far_from_the_origin(cell_type, dtype)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    u = dolfinx.fem.Function(Q, dtype=dtype)
    u.x.array[:], _ = dg1_dofs_far_from_the_origin(Q)
    u.x.scatter_forward()

    x, c = leopart.generation.mesh_fill(mesh, 10, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", [1])
    leopart.transfer.transfer_to_particles(p, p.property("v"), u)

    # The errors are up to 12 eps. Evaluated point by point on absolute
    # coordinates they were 100 to 1300 eps, and in float32 on
    # hexahedra the pull-back did not converge.
    expected = linear_far_from_the_origin(p.x.array, mesh.topology.dim)
    assert np.allclose(p.property("v").array[:, 0], expected,
                       rtol=0.0, atol=50 * np.finfo(dtype).eps)


def test_transfer_to_particles_zeroes_components_past_the_functions():
    # As the velocity of particles with three position components in a
    # 2D mesh
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
    u = dolfinx.fem.Function(Q)
    u.interpolate(lambda x: np.stack([1.0 + x[0], 2.0 + x[1]]))
    x, c = leopart.generation.mesh_fill(mesh, 3, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", [3])
    p.property("v").array[:] = 7.0
    leopart.transfer.transfer_to_particles(p, p.property("v"), u)
    assert np.allclose(p.property("v").array[:, :2],
                       p.x.array[:, :2] + [1.0, 2.0])
    assert not np.any(p.property("v").array[:, 2])


@pytest.mark.parametrize(("value_shape", "property_shape"),
                         [((2,), (1,)), ((2, 2), (3,))])
def test_transfer_to_particles_rejects_property_too_small(
        value_shape, property_shape):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, value_shape))
    u = dolfinx.fem.Function(Q)
    x, c = leopart.generation.mesh_fill(mesh, 3, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", list(property_shape))
    with pytest.raises(RuntimeError, match="value size"):
        leopart.transfer.transfer_to_particles(p, p.property("v"), u)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_transfer_to_particles_from_subspaces(cell_type, dtype):
    # A subspace's DoF map lists the DoF of every component, where a
    # blocked space's lists one DoF per basis function
    mesh = deformed_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    cell = mesh.basix_cell()
    W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([
        basix.ufl.element("Lagrange", cell, 2, shape=(gdim,), dtype=dtype),
        basix.ufl.element("Lagrange", cell, 1, dtype=dtype)]))
    w = dolfinx.fem.Function(W, dtype=dtype)
    rng = np.random.default_rng(1 + mesh.comm.rank)
    w.x.array[:] = rng.uniform(-1.0, 1.0, w.x.array.shape)
    w.x.scatter_forward()

    x, c = leopart.generation.mesh_fill(mesh, 7, seed=1)
    p = leopart.Particles(mesh.comm, x, c)

    # The velocity, the pressure, and one component of the velocity
    subfunctions = {"u": w.sub(0), "p": w.sub(1), "u1": w.sub(0).sub(1)}
    for name, f in subfunctions.items():
        p.add_property(name, list(f.function_space.value_shape) or [1])
        leopart.transfer.transfer_to_particles(p, p.property(name), f)
        expected = eval_at_particles(f, p)
        v = p.property(name).array.reshape(expected.shape)
        assert np.allclose(v, expected, rtol=0.0,
                           atol=1000 * np.finfo(dtype).eps), name


@pytest.mark.parametrize("num_sub_elements", [1, 2])
def test_transfer_to_particles_rejects_mixed_space(num_sub_elements):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    cell = mesh.basix_cell()
    elements = [basix.ufl.element("Lagrange", cell, 1),
                basix.ufl.element("Lagrange", cell, 2, shape=(2,))]
    Q = dolfinx.fem.functionspace(
        mesh, basix.ufl.mixed_element(elements[:num_sub_elements]))
    u = dolfinx.fem.Function(Q)
    x, c = leopart.generation.mesh_fill(mesh, 3, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", [3])
    with pytest.raises(RuntimeError, match="mixed spaces"):
        leopart.transfer.transfer_to_particles(p, p.property("v"), u)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("shape", [(1,), (2,)])
def test_transfer_to_function(k, dtype, cell_type, shape):
    mesh = create_mesh(cell_type, dtype, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", k, shape))

    npart = Q.dofmap.dof_layout.num_dofs
    x, c = leopart.generation.mesh_fill(mesh, npart, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(mesh.comm, x, c)

    # Function is exactly represented in FE space
    def sq_val(x):
        return np.stack([x[i] ** k for i in range(shape[0])])

    uh_exact = dolfinx.fem.Function(Q, dtype=dtype)
    uh_exact.interpolate(sq_val)
    uh_exact.x.scatter_forward()

    p.add_property("v", shape)
    p.property("v").array[:] = sq_val(p.x.array.T).T

    # Transfer from particles to function
    u = dolfinx.fem.Function(Q, dtype=dtype)
    leopart.transfer.transfer_to_function(u, p, p.property("v"))

    l2error = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(
            (u - uh_exact)**2 * ufl.dx, dtype=dtype)), op=MPI.SUM)
    # In float32 the positions and data are rounded to about 1e-7, and
    # the rounding is amplified by the conditioning of each cell's
    # least squares problem
    tol = {np.float32: 1e-8, np.float64: 1e-10}[dtype]
    assert l2error < tol


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_transfer_to_function_far_from_the_origin(dtype, cell_type):
    mesh = mesh_far_from_the_origin(cell_type, dtype)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))

    # Every cell has its own random layout of particles, and the worst
    # conditioned of the cells' problems sets the error: eight particles
    # per DoF keep it from the layouts that two allow (up to 20000 eps
    # on hexahedra in float64, over 30 seeds)
    x, c = leopart.generation.mesh_fill(
        mesh, 8 * Q.dofmap.dof_layout.num_dofs, seed=1)
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", [1])
    p.property("v").array[:, 0] = linear_far_from_the_origin(
        p.x.array, mesh.topology.dim)

    u = dolfinx.fem.Function(Q, dtype=dtype)
    leopart.transfer.transfer_to_function(u, p, p.property("v"))

    expected, owned = dg1_dofs_far_from_the_origin(Q)
    # The errors are up to 520 eps over 30 seeds, as they are at the
    # origin, from the conditioning of each cell's problem. Pulled back
    # on absolute coordinates, in float32 on hexahedra the pull-back
    # did not converge.
    assert np.allclose(u.x.array[owned], expected[owned],
                       rtol=0.0, atol=1000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.quadrilateral])
def test_transfer_to_function_in_cells(dtype, cell_type):
    """Only the given cells are projected in: the DoFs of the others
    keep their values, also those of cells without any particles, in
    which the projection would fail"""
    mesh = create_mesh(cell_type, dtype, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local

    # Particles in every second cell, and a third of those cells left
    # out of the projection
    x, c = leopart.generation.mesh_fill(
        mesh, 8 * Q.dofmap.dof_layout.num_dofs, seed=1)
    keep = c % 2 == 0
    p = leopart.Particles(mesh.comm, x[keep], c[keep])
    p.add_property("v", [1])
    p.property("v").array[:, 0] = 1.0 + 2.0 * p.x.array[:, 0]
    cells = np.arange(0, num_cells, 2, dtype=np.int32)
    cells = cells[cells % 3 != 0]

    u = dolfinx.fem.Function(Q, dtype=dtype)
    u.x.array[:] = -7.0
    with pytest.raises(RuntimeError, match="Projection failed"):
        leopart.transfer.transfer_to_function(u, p, p.property("v"))

    u.x.array[:] = -7.0
    leopart.transfer.transfer_to_function(u, p, p.property("v"), cells)

    expected = np.full_like(u.x.array, -7.0)
    dofs = Q.dofmap.list[cells].ravel()
    expected[dofs] = 1.0 + 2.0 * Q.tabulate_dof_coordinates()[dofs, 0]
    assert np.allclose(u.x.array, expected,
                       rtol=0.0, atol=1000 * np.finfo(dtype).eps)

    # No cells: nothing changes
    leopart.transfer.transfer_to_function(
        u, p, p.property("v"), np.empty(0, dtype=np.int32))
    assert np.allclose(u.x.array, expected,
                       rtol=0.0, atol=1000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_constrained_transfer_to_function(k, dtype, cell_type):
    # Mesh mush align with discontinuity
    nele = 4
    x0 = 0.5
    assert np.isclose((nele * x0) % 2.0, 0.0)

    mesh = create_mesh(cell_type, dtype, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", k))

    x, c = leopart.generation.generate_at_dof_coords(Q)
    p = leopart.Particles(mesh.comm, x, c)

    # Function is exactly represented in FE space
    def unconstrained_func(x):
        return x[0]

    # Constrained function is also exactly represented in FE space
    def constrained_func(x):
        return np.where(x[0] < x0, unconstrained_func(x), x0)

    # Interpolate the constrained function exactly
    uh_exact = dolfinx.fem.Function(Q, dtype=dtype)
    uh_exact.x.array[:] = x0
    cells = dolfinx.mesh.locate_entities(
        mesh, mesh.topology.dim, lambda x: x[0] < x0 + np.finfo(dtype).eps)
    uh_exact.interpolate(constrained_func, cells0=cells)
    uh_exact.x.scatter_forward()

    # Set the particle data to the *un*constrained function
    p.add_property("v", [1])
    p.property("v").array[:] = unconstrained_func(
        p.x.array.T).reshape((-1, 1))

    # Transfer the *un*constrained particle data to the FE function using
    # constrained solve
    u = dolfinx.fem.Function(Q, dtype=dtype)
    leopart.transfer.transfer_to_function_constrained(
        u, p, p.property("v"), 0.0, 0.5)

    l2error = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(
            (u - uh_exact)**2 * ufl.dx, dtype=dtype)), op=MPI.SUM)
    assert l2error < np.finfo(dtype).eps


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.tetrahedron,
                                       dolfinx.mesh.CellType.quadrilateral,
                                       dolfinx.mesh.CellType.hexahedron])
def test_transfer_to_function_convergence(k, dtype, cell_type):
    num_eles = np.array([4, 8], dtype=int)
    h_vals = 1.0 / num_eles
    l2_errors = np.zeros_like(num_eles, dtype=np.double)
    for run_num, n_ele in enumerate(num_eles):
        mesh = create_mesh(cell_type, dtype, n_ele)
        Q = dolfinx.fem.functionspace(mesh, ("DG", k))
        Q_high = dolfinx.fem.functionspace(mesh, ("DG", k))

        dofs_per_cell = Q.dofmap.dof_layout.num_dofs
        npart = 2 * dofs_per_cell

        x, c = leopart.generation.mesh_fill(mesh, npart, seed=1)
        if mesh.geometry.dim == 2:
            x = np.c_[x, np.zeros_like(x[:, 0])]
        p = leopart.Particles(mesh.comm, x, c)

        # Function is exactly represented in FE space
        def func(x, gdim=mesh.geometry.dim):
            return np.prod(
                [np.sin(np.pi * x[d]) for d in range(gdim)],
                axis=0)

        p.add_property("v", [1])
        p.property("v").array.T[:] = func(p.x.array.T)

        # Transfer from particles to function
        u = dolfinx.fem.Function(Q, dtype=dtype)
        leopart.transfer.transfer_to_function(u, p, p.property("v"))

        uh_exact = dolfinx.fem.Function(Q_high, dtype=dtype)
        uh_exact.interpolate(func)
        uh_exact.x.scatter_forward()

        l2error = mesh.comm.allreduce(
            dolfinx.fem.assemble_scalar(dolfinx.fem.form(
                (u - uh_exact)**2 * ufl.dx, dtype=dtype)), op=MPI.SUM)
        l2_errors[run_num] = l2error

    rates = (np.log(l2_errors[1:] / l2_errors[:-1])
             / np.log(h_vals[1:] / h_vals[:-1]))

    assert np.all(rates > k + 0.9)


def particles_for_projection(Q, property_shape):
    """Particles filling Q's mesh, twice as many per cell as Q has DoFs
    per cell, carrying a property "v" of the given shape set to one."""
    mesh = Q.mesh
    np_per_cell = 2 * Q.dofmap.dof_layout.num_dofs
    x, c = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", list(property_shape))
    p.property("v").array[:] = 1.0
    return p


@pytest.mark.parametrize("element", [("Lagrange", 1), ("Lagrange", 2),
                                     ("Lagrange", 1, (2,))])
def test_transfer_to_function_rejects_continuous_space(element):
    # Shared DoFs would take the value from whichever cell was solved last
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, element)
    p = particles_for_projection(Q, Q.value_shape or (1,))
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="discontinuous"):
        leopart.transfer.transfer_to_function(u, p, p.property("v"))


@pytest.mark.parametrize("family", ["RT", "N1curl"])
def test_transfer_to_function_rejects_vector_valued_basis(family):
    # Discontinuous variants, so that only the vector-valued basis is at
    # fault
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(
        mesh, basix.ufl.element(family, mesh.basix_cell(), 1,
                                discontinuous=True))
    p = particles_for_projection(Q, Q.value_shape)
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="scalar-valued basis"):
        leopart.transfer.transfer_to_function(u, p, p.property("v"))


@pytest.mark.parametrize(("value_shape", "property_shape"),
                         [((), (2,)), ((2,), (1,)), ((2,), (3,))])
def test_transfer_to_function_rejects_property_size_mismatch(
        value_shape, property_shape):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1, value_shape))
    p = particles_for_projection(Q, property_shape)
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="value size"):
        leopart.transfer.transfer_to_function(u, p, p.property("v"))


def test_transfer_to_function_rejects_integer_property():
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p = particles_for_projection(Q, (1,))
    p.add_property("n", [1], np.int32)
    u = dolfinx.fem.Function(Q)
    with pytest.raises(TypeError):
        leopart.transfer.transfer_to_function(u, p, p.property("n"))


def test_constrained_transfer_rejects_blocked_space():
    # Only the first component would be projected
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1, (2,)))
    p = particles_for_projection(Q, (2,))
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="block size"):
        leopart.transfer.transfer_to_function_constrained(
            u, p, p.property("v"), 0.0, 1.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("k", "cell_type"), [
    (1, dolfinx.mesh.CellType.triangle),
    (2, dolfinx.mesh.CellType.triangle),
    (1, dolfinx.mesh.CellType.tetrahedron),
    (1, dolfinx.mesh.CellType.quadrilateral),
    (2, dolfinx.mesh.CellType.hexahedron)])
def test_transfer_to_function_rejects_too_few_particles(k, dtype, cell_type):
    # One particle fewer than basis functions in each cell: the cell's
    # matrix is singular, but its last pivot is zero only to rounding,
    # and for some seeds it is positive in every cell
    mesh = create_mesh(cell_type, dtype, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", k))
    u = dolfinx.fem.Function(Q, dtype=dtype)
    for seed in range(20):
        x, c = leopart.generation.mesh_fill(
            mesh, Q.dofmap.dof_layout.num_dofs - 1, seed=seed)
        p = leopart.Particles(mesh.comm, x, c)
        p.add_property("v", [1])
        p.property("v").array[:] = 1.0
        with pytest.raises(RuntimeError, match="Projection failed in cell"):
            leopart.transfer.transfer_to_function(u, p, p.property("v"))


def test_constrained_transfer_rejects_infeasible_bounds():
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p = particles_for_projection(Q, (1,))
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="Projection failed in cell"):
        leopart.transfer.transfer_to_function_constrained(
            u, p, p.property("v"), 1.0, 0.0)
