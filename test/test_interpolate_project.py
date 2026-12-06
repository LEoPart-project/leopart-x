# Copyright (c) 2023 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import basix.ufl
import dolfinx
import leopart.cpp as pyleopart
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
    x = p.x().data()
    x3 = np.zeros((x.shape[0], 3), dtype=x.dtype)
    x3[:, :x.shape[1]] = x
    return f.eval(x3, p.particle_to_cell())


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
    x, c = pyleopart.mesh_fill(mesh._cpp_object, npart, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    ptcls = pyleopart.Particles(mesh.comm, x, c)

    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cells_to_cull = [0, num_cells - 1]
    assert cells_to_cull[0] != cells_to_cull[1]

    num_to_delete = 1
    for c in cells_to_cull:
        offsets = ptcls.cell_offsets()
        np_cell = offsets[c + 1] - offsets[c]
        ptcls.delete_particles(
            np.arange(offsets[c], offsets[c] + num_to_delete,
                      dtype=np.int32))
        offsets = ptcls.cell_offsets()
        assert offsets[c + 1] - offsets[c] == np_cell - num_to_delete

    u = dolfinx.fem.Function(Q, dtype=dtype)
    deficient_cells = pyleopart.find_deficient_cells(u._cpp_object, ptcls)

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
    x, c = pyleopart.mesh_fill(mesh._cpp_object, npart, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = pyleopart.Particles(mesh.comm, x, c)

    # Function is exactly represented in FE space
    def sq_val(x):
        return np.stack([x[i] ** k for i in range(shape[0])])

    u = dolfinx.fem.Function(Q, dtype=dtype)
    u.interpolate(sq_val)
    u.x.scatter_forward()

    p.add_field("v", shape)
    v = p.field("v")

    # Transfer from function to particles
    pyleopart.transfer_to_particles(p, v, u._cpp_object)

    expected = sq_val(p.x().data().T).T
    assert np.all(
        np.isclose(v.data(), expected,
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

    x, c = pyleopart.mesh_fill(mesh._cpp_object, 7, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", list(Q.value_shape) or [1])
    pyleopart.transfer_to_particles(p, p.field("v"), u._cpp_object)

    expected = eval_at_particles(u, p)
    v = p.field("v").data().reshape(expected.shape)
    assert np.allclose(
        v, expected, rtol=0.0,
        atol=1000 * np.finfo(dtype).eps * max(1.0, np.abs(expected).max()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [dolfinx.mesh.CellType.triangle,
                                       dolfinx.mesh.CellType.hexahedron])
@pytest.mark.parametrize("element", ELEMENTS)
def test_accumulate_to_particles_combines_field_and_function(
        element, cell_type, dtype):
    # a v + b u(x_p) against the two formed apart, with a field of one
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

    x, c = pyleopart.mesh_fill(mesh._cpp_object, 7, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    value_size = int(np.prod(Q.value_shape, dtype=int))
    p.add_field("u", [value_size + 1])
    p.add_field("v", [value_size + 1])
    pyleopart.transfer_to_particles(p, p.field("u"), u._cpp_object)
    u_p = p.field("u").data().copy()
    v0 = rng.uniform(-1.0, 1.0, u_p.shape).astype(dtype)
    atol = 100 * np.finfo(dtype).eps * max(1.0, np.abs(u_p).max())

    a, b = 0.75, -2.5
    p.field("v").data()[:] = v0
    pyleopart.accumulate_to_particles(p, p.field("v"), a, b, u._cpp_object)
    assert np.allclose(p.field("v").data(), a * v0 + b * u_p,
                       rtol=0.0, atol=atol)
    assert np.array_equal(p.field("v").data()[:, -1], dtype(a) * v0[:, -1])

    # A field scaled by zero is not read
    p.field("v").data()[:] = np.nan
    pyleopart.accumulate_to_particles(p, p.field("v"), 0.0, b, u._cpp_object)
    assert np.allclose(p.field("v").data(), b * u_p, rtol=0.0, atol=atol)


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

    x, c = pyleopart.mesh_fill(mesh._cpp_object, 10, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", [1])
    pyleopart.transfer_to_particles(p, p.field("v"), u._cpp_object)

    # The errors are up to 12 eps. Evaluated point by point on absolute
    # coordinates they were 100 to 1300 eps, and in float32 on
    # hexahedra the pull-back did not converge.
    expected = linear_far_from_the_origin(p.x().data(), mesh.topology.dim)
    assert np.allclose(p.field("v").data()[:, 0], expected,
                       rtol=0.0, atol=50 * np.finfo(dtype).eps)


def test_transfer_to_particles_zeroes_components_past_the_functions():
    # As the velocity of particles with three position components in a
    # 2D mesh
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
    u = dolfinx.fem.Function(Q)
    u.interpolate(lambda x: np.stack([1.0 + x[0], 2.0 + x[1]]))
    x, c = pyleopart.mesh_fill(mesh._cpp_object, 3, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", [3])
    p.field("v").data()[:] = 7.0
    pyleopart.transfer_to_particles(p, p.field("v"), u._cpp_object)
    assert np.allclose(p.field("v").data()[:, :2],
                       p.x().data()[:, :2] + [1.0, 2.0])
    assert not np.any(p.field("v").data()[:, 2])


@pytest.mark.parametrize(("value_shape", "field_shape"),
                         [((2,), (1,)), ((2, 2), (3,))])
def test_transfer_to_particles_rejects_field_too_small(
        value_shape, field_shape):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, value_shape))
    u = dolfinx.fem.Function(Q)
    x, c = pyleopart.mesh_fill(mesh._cpp_object, 3, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", list(field_shape))
    with pytest.raises(RuntimeError, match="value size"):
        pyleopart.transfer_to_particles(p, p.field("v"), u._cpp_object)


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

    x, c = pyleopart.mesh_fill(mesh._cpp_object, 7, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)

    # The velocity, the pressure, and one component of the velocity
    subfunctions = {"u": w.sub(0), "p": w.sub(1), "u1": w.sub(0).sub(1)}
    for name, f in subfunctions.items():
        p.add_field(name, list(f.function_space.value_shape) or [1])
        pyleopart.transfer_to_particles(p, p.field(name), f._cpp_object)
        expected = eval_at_particles(f, p)
        v = p.field(name).data().reshape(expected.shape)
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
    x, c = pyleopart.mesh_fill(mesh._cpp_object, 3, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", [3])
    with pytest.raises(RuntimeError, match="mixed spaces"):
        pyleopart.transfer_to_particles(p, p.field("v"), u._cpp_object)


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
    x, c = pyleopart.mesh_fill(mesh._cpp_object, npart, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = pyleopart.Particles(mesh.comm, x, c)

    # Function is exactly represented in FE space
    def sq_val(x):
        return np.stack([x[i] ** k for i in range(shape[0])])

    uh_exact = dolfinx.fem.Function(Q, dtype=dtype)
    uh_exact.interpolate(sq_val)
    uh_exact.x.scatter_forward()

    p.add_field("v", shape)
    p.field("v").data()[:] = sq_val(p.x().data().T).T

    # Transfer from particles to function
    u = dolfinx.fem.Function(Q, dtype=dtype)
    pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))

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
    x, c = pyleopart.mesh_fill(
        mesh._cpp_object, 8 * Q.dofmap.dof_layout.num_dofs, seed=1)
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", [1])
    p.field("v").data()[:, 0] = linear_far_from_the_origin(
        p.x().data(), mesh.topology.dim)

    u = dolfinx.fem.Function(Q, dtype=dtype)
    pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))

    expected, owned = dg1_dofs_far_from_the_origin(Q)
    # The errors are up to 520 eps over 30 seeds, as they are at the
    # origin, from the conditioning of each cell's problem. Pulled back
    # on absolute coordinates, in float32 on hexahedra the pull-back
    # did not converge.
    assert np.allclose(u.x.array[owned], expected[owned],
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

    x, c = pyleopart.generate_at_dof_coords(Q._cpp_object)
    p = pyleopart.Particles(mesh.comm, x, c)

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
    p.add_field("v", [1])
    p.field("v").data()[:] = unconstrained_func(
        p.x().data().T).reshape((-1, 1))

    # Transfer the *un*constrained particle data to the FE function using
    # constrained solve
    u = dolfinx.fem.Function(Q, dtype=dtype)
    pyleopart.transfer_to_function_constrained(
        u._cpp_object, p, p.field("v"), 0.0, 0.5)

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

        x, c = pyleopart.mesh_fill(mesh._cpp_object, npart, seed=1)
        if mesh.geometry.dim == 2:
            x = np.c_[x, np.zeros_like(x[:, 0])]
        p = pyleopart.Particles(mesh.comm, x, c)

        # Function is exactly represented in FE space
        def func(x, gdim=mesh.geometry.dim):
            return np.prod(
                [np.sin(np.pi * x[d]) for d in range(gdim)],
                axis=0)

        p.add_field("v", [1])
        p.field("v").data().T[:] = func(p.x().data().T)

        # Transfer from particles to function
        u = dolfinx.fem.Function(Q, dtype=dtype)
        pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))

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


def particles_for_projection(Q, field_shape):
    """Particles filling Q's mesh, twice as many per cell as Q has DoFs
    per cell, carrying a field "v" of the given shape set to one."""
    mesh = Q.mesh
    np_per_cell = 2 * Q.dofmap.dof_layout.num_dofs
    x, c = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("v", list(field_shape))
    p.field("v").data()[:] = 1.0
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
        pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))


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
        pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))


@pytest.mark.parametrize(("value_shape", "field_shape"),
                         [((), (2,)), ((2,), (1,)), ((2,), (3,))])
def test_transfer_to_function_rejects_field_size_mismatch(
        value_shape, field_shape):
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1, value_shape))
    p = particles_for_projection(Q, field_shape)
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="value size"):
        pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))


def test_transfer_to_function_rejects_integer_field():
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p = particles_for_projection(Q, (1,))
    p.add_field("n", [1], np.int32)
    u = dolfinx.fem.Function(Q)
    with pytest.raises(TypeError):
        pyleopart.transfer_to_function(u._cpp_object, p, p.field("n"))


def test_constrained_transfer_rejects_blocked_space():
    # Only the first component would be projected
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1, (2,)))
    p = particles_for_projection(Q, (2,))
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="block size"):
        pyleopart.transfer_to_function_constrained(
            u._cpp_object, p, p.field("v"), 0.0, 1.0)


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
        x, c = pyleopart.mesh_fill(
            mesh._cpp_object, Q.dofmap.dof_layout.num_dofs - 1, seed=seed)
        p = pyleopart.Particles(mesh.comm, x, c)
        p.add_field("v", [1])
        p.field("v").data()[:] = 1.0
        with pytest.raises(RuntimeError, match="Projection failed in cell"):
            pyleopart.transfer_to_function(u._cpp_object, p, p.field("v"))


def test_constrained_transfer_rejects_infeasible_bounds():
    mesh = create_mesh(dolfinx.mesh.CellType.triangle, np.float64, 4)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p = particles_for_projection(Q, (1,))
    u = dolfinx.fem.Function(Q)
    with pytest.raises(RuntimeError, match="Projection failed in cell"):
        pyleopart.transfer_to_function_constrained(
            u._cpp_object, p, p.field("v"), 1.0, 0.0)
