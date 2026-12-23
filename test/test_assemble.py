# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart
import ufl

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]


def create_mesh(cell_type, dtype, n, deform=False):
    """A unit square or cube. Deformed, its quadrilaterals and hexahedra
    are not affine."""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    mesh_fn = {2: dolfinx.mesh.create_unit_square,
               3: dolfinx.mesh.create_unit_cube}
    mesh = mesh_fn[tdim](MPI.COMM_WORLD, *[n] * tdim, cell_type=cell_type,
                         dtype=dtype)
    if deform:
        x = mesh.geometry.x
        x[:, 0] += 0.08 * np.sin(2.5 * x[:, 1]) * (1 + x[:, 0])
        x[:, 1] += 0.05 * x[:, 0] * x[:, 1]
    return mesh


def create_particles(V):
    """Particles filling V's mesh, twice as many per cell as V has
    scalar DoFs per cell, with a property "v" of V's value shape."""
    mesh = V.mesh
    np_per_cell = 2 * V.dofmap.dof_layout.num_dofs
    x, c = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(mesh.comm, x, c)
    p.add_property("v", list(V.value_shape or (1,)))
    return p


def eval_at_particles(f, p):
    """The function at the particles' positions, evaluated by DOLFINx
    point by point."""
    x = p.x().array
    x3 = np.zeros((x.shape[0], 3), dtype=x.dtype)
    x3[:, :x.shape[1]] = x
    return f.eval(x3, p.particle_to_cell())


def smooth_function(V, dtype, shift):
    """A function of V that is not in a smaller polynomial space"""
    def scalar(x, k):
        return np.sin(3 * x[0] + k + shift) * np.cos(2 * x[1] - k) + x[0]

    f = dolfinx.fem.Function(V, dtype=dtype)
    if V.value_size == 1:
        f.interpolate(lambda x: scalar(x, 0))
    else:
        f.interpolate(
            lambda x: np.stack([scalar(x, k) for k in range(V.value_size)]))
    f.x.scatter_forward()
    return f


def mass_form(V, dtype):
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    return dolfinx.fem.form(ufl.inner(u, v) * ufl.dx, dtype=dtype)


def assemble(V, p, dtype, bcs=None, diag=1.0):
    """The particles' mass matrix and the load vector of the property "v",
    with ghost contributions sent to their owners"""
    A = dolfinx.fem.create_matrix(mass_form(V, dtype))
    assert leopart.forms.assemble_matrix(
        A, leopart.forms.mass_form(V, p), bcs, diag) is A
    A.scatter_reverse()
    b = dolfinx.fem.create_vector(V, dtype)
    array = b.array
    array[:] = 0
    assert leopart.forms.assemble_vector(
        array, leopart.forms.load_form(V, p, p.property("v"))) is array
    b.scatter_reverse(dolfinx.la.InsertMode.add)
    return A, b


def num_owned(V):
    return V.dofmap.index_map.size_local * V.dofmap.index_map_bs


def on_columns(A, V, f):
    """The DoFs of a function on the columns of a matrix, whose ghosts
    are not those of the function space"""
    x = dolfinx.la.vector(A.index_map(1), V.dofmap.index_map_bs,
                          dtype=f.x.array.dtype)
    x.array[:num_owned(V)] = f.x.array[:num_owned(V)]
    x.scatter_forward()
    return x.array


@pytest.mark.parametrize("deform", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
@pytest.mark.parametrize("element", [("Lagrange", 1), ("Lagrange", 2),
                                     ("Lagrange", 3), ("DG", 1), ("DG", 2),
                                     ("Lagrange", 2, (2,)), ("DG", 1, (3,))])
def test_against_functions_at_particles(element, cell_type, dtype, deform):
    # With w and u in the space and the property w(x_p):
    #   M w = b, and u^T M w = u^T b = sum_p u(x_p) w(x_p),
    # the sum from DOLFINx's evaluation of the functions
    mesh = create_mesh(cell_type, dtype, 3, deform)
    comm = mesh.comm
    V = dolfinx.fem.functionspace(mesh, element)
    p = create_particles(V)
    w, u = smooth_function(V, dtype, 0), smooth_function(V, dtype, 1)
    w_p, u_p = eval_at_particles(w, p), eval_at_particles(u, p)
    prop = p.property("v").array
    prop[:] = w_p.reshape(prop.shape)

    A, b = assemble(V, p, dtype)
    n = num_owned(V)
    Mw = (A.to_scipy() @ on_columns(A, V, w))[:n]
    eps = np.finfo(dtype).eps
    scale = comm.allreduce(np.abs(b.array[:n]).max(initial=0), op=MPI.MAX)
    assert np.abs(Mw - b.array[:n]).max(initial=0) < 200 * eps * scale

    u_owned = u.x.array[:n].astype(np.float64)
    uMw = comm.allreduce(u_owned @ Mw, op=MPI.SUM)
    ub = comm.allreduce(u_owned @ b.array[:n], op=MPI.SUM)
    exact = comm.allreduce(
        np.sum(u_p.astype(np.float64) * w_p.astype(np.float64)), op=MPI.SUM)
    assert uMw == pytest.approx(exact, rel=2000 * eps)
    assert ub == pytest.approx(exact, rel=2000 * eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
@pytest.mark.parametrize("element", [("DG", 1), ("DG", 2), ("DG", 1, (2,))])
def test_discontinuous_space_matches_local_projection(element, cell_type,
                                                      dtype):
    mesh = create_mesh(cell_type, dtype, 3)
    V = dolfinx.fem.functionspace(mesh, element)
    p = create_particles(V)
    prop = p.property("v").array
    prop[:] = np.random.default_rng(3 + mesh.comm.rank).random(prop.shape)
    A, b = assemble(V, p, dtype)

    f = dolfinx.fem.Function(V, dtype=dtype)
    leopart.transfer.transfer_to_function(f, p, p.property("v"))

    # No DoF is shared, so the owned DoFs' block is the whole system,
    # and it couples the DoFs of a cell only, block by block
    n = num_owned(V)
    M = A.to_scipy().toarray().astype(np.float64)[:n, :n]
    bs = V.dofmap.index_map_bs
    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    coupled = np.zeros_like(M, dtype=bool)
    for dofs in V.dofmap.list[:num_cells]:
        for k in range(bs):
            coupled[np.ix_(dofs * bs + k, dofs * bs + k)] = True
    assert np.all(M[~coupled] == 0)
    assert np.allclose(M, M.T, rtol=10 * np.finfo(dtype).eps, atol=0)

    x = np.linalg.solve(M, b.array[:n].astype(np.float64))
    tol = 1e-9 if dtype == np.float64 else 2e-2
    assert np.abs(x - f.x.array[:n]).max() < tol * np.abs(x).max()


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("cell_type", cell_types)
def test_continuous_space_reproduces_function(k, cell_type):
    # Solved with PETSc, so that it runs on any number of processes
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(cell_type, np.float64, 4, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", k))
    p = create_particles(V)
    w = smooth_function(V, np.float64, 0)
    p.property("v").array[:] = eval_at_particles(w, p)

    A = dolfinx.fem.petsc.create_matrix(mass_form(V, np.float64))
    assert leopart.forms.assemble_matrix(A, leopart.forms.mass_form(V, p)) is A
    A.assemble()
    b = dolfinx.fem.petsc.create_vector(V)
    with b.localForm() as b_local:
        b_local.set(0)
    assert leopart.forms.assemble_vector(
        b, leopart.forms.load_form(V, p, p.property("v"))) is b
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    ksp = PETSc.KSP().create(mesh.comm)
    ksp.setOperators(A)
    ksp.setType("cg")
    ksp.getPC().setType("jacobi")
    ksp.setTolerances(rtol=1e-13, atol=0, max_it=2000)
    x = b.duplicate()
    ksp.solve(b, x)
    n = num_owned(V)
    assert np.abs(x.array_r - w.x.array[:n]).max() < 1e-9
    for obj in (ksp, x, b, A):
        obj.destroy()


@pytest.mark.parametrize("element", [("Lagrange", 2), ("Lagrange", 1, (2,)),
                                     ("DG", 1)])
def test_petsc_matches_matrix_csr(element):
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(CellType.triangle, np.float64, 4)
    V = dolfinx.fem.functionspace(mesh, element)
    p = create_particles(V)
    prop = p.property("v").array
    prop[:] = np.random.default_rng(5 + mesh.comm.rank).random(prop.shape)
    A, b = assemble(V, p, np.float64)
    n = num_owned(V)

    A_petsc = dolfinx.fem.petsc.create_matrix(mass_form(V, np.float64))
    leopart.forms.assemble_matrix(A_petsc, leopart.forms.mass_form(V, p))
    A_petsc.assemble()
    b_petsc = dolfinx.fem.petsc.create_vector(V)
    with b_petsc.localForm() as b_local:
        b_local.set(0)
    leopart.forms.assemble_vector(
        b_petsc, leopart.forms.load_form(V, p, p.property("v")))
    b_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD,
                        mode=PETSc.ScatterMode.REVERSE)
    assert np.allclose(b_petsc.array_r, b.array[:n], rtol=1e-13, atol=1e-14)

    # The matrices by their action on a function
    w = smooth_function(V, np.float64, 0)
    Mw = (A.to_scipy() @ on_columns(A, V, w))[:n]
    x, y = A_petsc.createVecs()
    x.array_w[:] = w.x.array[:n]
    A_petsc.mult(x, y)
    assert np.allclose(y.array_r, Mw, rtol=1e-12, atol=1e-13)
    for obj in (x, y, b_petsc, A_petsc):
        obj.destroy()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_boundary_conditions_and_other_forms(dtype):
    mesh = create_mesh(CellType.triangle, dtype, 4)
    comm = mesh.comm
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(V)
    p.property("v").array[:] = 1.0

    # A cell without particles adds nothing
    offsets = p.cell_offsets()
    if len(offsets) > 1 and offsets[1] > offsets[0]:
        p.delete_particles(np.arange(offsets[0], offsets[1], dtype=np.int32))

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, facets)
    bc = dolfinx.fem.dirichletbc(dtype(0), dofs, V)

    # Rows and columns of DoFs with a boundary condition are left out,
    # and diag is on their diagonal
    A, _ = assemble(V, p, dtype)
    A_bc, _ = assemble(V, p, dtype, [bc], diag=0.25)
    M, M_bc = A.to_scipy().toarray(), A_bc.to_scipy().toarray()
    n = num_owned(V)
    index_map = V.dofmap.index_map
    bc_global = np.concatenate(comm.allgather(index_map.local_to_global(dofs)))
    columns = A.index_map(1).local_to_global(
        np.arange(M.shape[1], dtype=np.int32))
    owned_bc = dofs[dofs < n]
    expected = M.copy()
    expected[owned_bc, :] = 0
    expected[:, np.isin(columns, bc_global)] = 0
    expected[owned_bc, owned_bc] = 0.25
    rtol = 10 * np.finfo(dtype).eps
    assert np.allclose(M_bc[:n], expected[:n], rtol=rtol, atol=0)
    assert comm.allreduce(np.abs(M[:n]).max(initial=0), op=MPI.MAX) > 0

    # Added to the matrix of another form
    a = mass_form(V, dtype)
    A_dx = dolfinx.fem.assemble_matrix(a)
    A_dx.scatter_reverse()
    A_sum = dolfinx.fem.create_matrix(a)
    dolfinx.fem.assemble_matrix(A_sum, a)
    leopart.forms.assemble_matrix(A_sum, leopart.forms.mass_form(V, p))
    A_sum.scatter_reverse()
    assert np.allclose(A_sum.to_scipy().toarray()[:n],
                       (A_dx.to_scipy().toarray() + M)[:n], rtol=rtol, atol=0)


def test_particles_are_read_at_each_assembly():
    # The basis sums to one, so the matrix's entries sum to the number
    # of particles, and the load vector's to the sum of the property
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    comm = mesh.comm
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    n = num_owned(V)
    p = create_particles(V)

    def sums():
        A, b = assemble(V, p, np.float64)
        return (comm.allreduce(A.to_scipy()[:n].sum(), op=MPI.SUM),
                comm.allreduce(b.array[:n].sum(), op=MPI.SUM),
                comm.allreduce(p.property("v").array.shape[0], op=MPI.SUM))

    p.property("v").array[:] = 1.0
    matrix_sum, vector_sum, num_particles = sums()
    assert matrix_sum == pytest.approx(num_particles)
    assert vector_sum == pytest.approx(num_particles)

    # Every other particle deleted, and the property doubled
    num_local = p.property("v").array.shape[0]
    p.delete_particles(np.arange(0, num_local, 2, dtype=np.int32))
    p.property("v").array[:] = 2.0
    matrix_sum, vector_sum, num_remaining = sums()
    assert num_remaining < num_particles
    assert matrix_sum == pytest.approx(num_remaining)
    assert vector_sum == pytest.approx(2 * num_remaining)


def test_form_reads_positions_at_each_assembly():
    # One form assembled twice, the particles moved within their cells
    # in between. They are few enough to be in one batch.
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(V)
    form = dolfinx.fem.Form(leopart.cpp.mass_form(
        V._cpp_object, p._cpp_object))
    coeffs = {(dolfinx.fem.IntegralType.cell, 0):
              leopart.cpp.cell_coefficients(V._cpp_object)}

    def assemble_form():
        A = dolfinx.fem.create_matrix(mass_form(V, np.float64))
        dolfinx.fem.assemble_matrix(A, form, coeffs=coeffs)
        return A.data.copy()

    first = assemble_form()
    x, _ = leopart.generation.mesh_fill(
        mesh, 2 * V.dofmap.dof_layout.num_dofs, seed=2)
    p.x().array[:, :2] = x
    moved = assemble_form()
    if x.shape[0] > 0:
        assert not np.allclose(moved, first)
    A_fresh = dolfinx.fem.create_matrix(mass_form(V, np.float64))
    leopart.forms.assemble_matrix(A_fresh, leopart.forms.mass_form(V, p))
    assert np.array_equal(moved, A_fresh.data)


@pytest.mark.parametrize("family", ["RT", "N1curl"])
def test_rejects_vector_valued_basis(family):
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, (family, 1))
    p = create_particles(V)
    A = dolfinx.fem.create_matrix(mass_form(V, np.float64))
    b = dolfinx.fem.create_vector(V, np.float64)
    with pytest.raises(RuntimeError, match="scalar-valued basis"):
        leopart.forms.assemble_matrix(A, leopart.forms.mass_form(V, p))
    with pytest.raises(RuntimeError, match="scalar-valued basis"):
        leopart.forms.assemble_vector(
            b.array, leopart.forms.load_form(V, p, p.property("v")))


def test_rejects_property_of_another_value_size():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(dolfinx.fem.functionspace(mesh, ("Lagrange", 1,
                                                          (2,))))
    b = dolfinx.fem.create_vector(V, np.float64)
    with pytest.raises(RuntimeError, match="value size"):
        leopart.forms.assemble_vector(
            b.array, leopart.forms.load_form(V, p, p.property("v")))
