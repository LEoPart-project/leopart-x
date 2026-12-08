# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart.cpp as pyleopart
import leopart.projection
import ufl

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]


def import_monolithic():
    """The reference solver, which needs PETSc in float64 with MUMPS"""
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")
    if not PETSc.Sys.hasExternalPackage("mumps"):
        pytest.skip("PETSc has no MUMPS")
    import monolithic
    return monolithic


def create_mesh(cell_type, n, dtype=np.float64,
                ghost_mode=dolfinx.mesh.GhostMode.shared_facet):
    """The square or cube [-1, 1]^d"""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    if tdim == 2:
        return dolfinx.mesh.create_rectangle(
            MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [n, n],
            cell_type=cell_type, dtype=dtype, ghost_mode=ghost_mode)
    return dolfinx.mesh.create_box(
        MPI.COMM_WORLD, [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], [n, n, n],
        cell_type=cell_type, dtype=dtype, ghost_mode=ghost_mode)


def swirl(mesh):
    """A velocity with no component normal to the boundary of
    [-1, 1]^d"""
    gdim = mesh.geometry.dim
    a = dolfinx.fem.Function(
        dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,))),
        dtype=mesh.geometry.x.dtype)

    def velocity(x):
        values = np.zeros((gdim, x.shape[1]))
        values[0] = x[1] * (1 - x[0] ** 2)
        values[1] = -x[0] * (1 - x[1] ** 2)
        return values

    a.interpolate(velocity)
    a.x.scatter_forward()
    return a


def create_particles(W, np_per_cell):
    """Particles filling W's mesh, with a scalar field "psi" """
    mesh = W.mesh
    x, c = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = pyleopart.Particles(mesh.comm, x, c)
    p.add_field("psi", [1])
    return p


def create_spaces(mesh, k, kt):
    """The spaces of the projection, of the Lagrange multiplier and of
    the flux variable, and the entity map of the facets' mesh"""
    facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
    W = dolfinx.fem.functionspace(mesh, ("DG", k))
    T = dolfinx.fem.functionspace(mesh, ("DG", kt))
    Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", k))
    return W, T, Wbar, entity_map


def num_owned(V):
    return V.dofmap.index_map.size_local


def integral(f):
    form = dolfinx.fem.form(f * ufl.dx)
    return form.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form),
                                    op=MPI.SUM)


def polynomial(x, k):
    return 1 + x[0] - 0.5 * x[1] + (x[0] * x[1] if k > 1 else 0.0)


def test_cell_boundary_measure():
    # Each interior facet is integrated over from both of its cells
    mesh = create_mesh(CellType.triangle, 3)
    ds = leopart.projection.cell_boundary_measure(mesh)
    one = dolfinx.fem.Constant(mesh, 1.0)
    perimeter = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(one * ds)), op=MPI.SUM)
    h = 2 / 3
    assert perimeter == pytest.approx(18 * (2 + np.sqrt(2)) * h)

    # The normal points out of each cell: the divergence theorem
    x = ufl.SpatialCoordinate(mesh)
    flux = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(
        ufl.dot(x, ufl.FacetNormal(mesh)) * ds)), op=MPI.SUM)
    assert flux == pytest.approx(2 * 4.0)


@pytest.mark.parametrize("theta", [0.5, 1.0])
@pytest.mark.parametrize(("k", "kt"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("cell_type", cell_types)
def test_monolithic_reproduces_function_at_rest(cell_type, k, kt, theta):
    # Without advection, a continuous psi0 sampled by the particles is
    # its own projection: the multiplier is zero, and the flux variable
    # is psi0 on the facets
    monolithic = import_monolithic()
    mesh = create_mesh(cell_type, 2)
    W, T, Wbar, entity_map = create_spaces(mesh, k, kt)
    psi0 = dolfinx.fem.Function(W)
    psi0.interpolate(lambda x: polynomial(x, k))
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    p.field("psi").data()[:, 0] = polynomial(p.x().data().T, k)

    a = dolfinx.fem.Constant(mesh, np.zeros(mesh.geometry.dim))
    forms = leopart.projection.pde_projection_forms(
        W, T, Wbar, psi0, a, 0.1, theta, 1e-6)
    psi, lam, psibar = monolithic.solve(forms, entity_map, p, p.field("psi"))

    comm = mesh.comm
    n = num_owned(W)
    assert np.abs(psi.x.array[:n] - psi0.x.array[:n]).max(initial=0) < 1e-9
    assert comm.allreduce(np.abs(lam.x.array).max(initial=0),
                          op=MPI.MAX) < 1e-8
    expected = dolfinx.fem.Function(Wbar)
    expected.interpolate(lambda x: polynomial(x, k))
    n = num_owned(Wbar)
    assert np.abs(psibar.x.array[:n]
                  - expected.x.array[:n]).max(initial=0) < 1e-6


@pytest.mark.parametrize("theta", [0.5, 1.0])
@pytest.mark.parametrize(("k", "kt"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("cell_type", cell_types)
def test_monolithic_conserves_mass(cell_type, k, kt, theta):
    # Whatever the particles' data, the projection has the integral of
    # psi0 when nothing flows through the boundary
    monolithic = import_monolithic()
    mesh = create_mesh(cell_type, 2)
    W, T, Wbar, entity_map = create_spaces(mesh, k, kt)
    psi0 = dolfinx.fem.Function(W)
    psi0.interpolate(lambda x: 1 + np.sin(2 * x[0]) * np.cos(x[1]))
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    field = p.field("psi").data()
    field[:] = np.random.default_rng(7 + mesh.comm.rank).random(field.shape)

    forms = leopart.projection.pde_projection_forms(
        W, T, Wbar, psi0, swirl(mesh), 0.1, theta, 1e-6)
    psi, lam, _ = monolithic.solve(forms, entity_map, p, p.field("psi"))

    mass0 = integral(psi0)
    assert abs(mass0) > 1
    assert integral(psi) == pytest.approx(mass0, rel=1e-11)

    # The data are not those of psi0, so the constraint is active
    assert mesh.comm.allreduce(np.abs(lam.x.array).max(initial=0),
                               op=MPI.MAX) > 1e-3


def compiled(forms, entity_map, dtype=np.float64):
    return leopart.projection.PDEProjectionForms(*dolfinx.fem.form(
        list(forms), dtype=dtype, entity_maps=[entity_map]))


def solve_condensed(forms, entity_map, p, spaces):
    """The PDE-constrained projection by static condensation, its
    system assembled into a PETSc matrix and solved by MUMPS"""
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    Wbar = spaces[2]
    sc = leopart.projection.PDEStaticCondensation(
        compiled(forms, entity_map), p, p.field("psi"))
    pattern = sc.create_sparsity_pattern()
    pattern.finalize()
    A = dolfinx.cpp.la.petsc.create_matrix(Wbar.mesh.comm, pattern)
    A.zeroEntries()
    b = dolfinx.fem.petsc.create_vector(Wbar)
    with b.localForm() as b_local:
        b_local.set(0)
    A_out, b_out = sc.assemble(A, b)
    assert A_out is A
    assert b_out is b
    A.assemble()
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    ksp = PETSc.KSP().create(Wbar.mesh.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")
    psi, lam, psibar = (dolfinx.fem.Function(V) for V in spaces)
    ksp.solve(b, psibar.x.petsc_vec)
    assert ksp.getConvergedReason() > 0
    psibar.x.scatter_forward()
    sc.backsubstitute(psibar, psi, lam)
    for obj in (ksp, b, A):
        obj.destroy()
    return psi, lam, psibar


def random_problem(cell_type, k, kt, theta, dtype=np.float64, **kwargs):
    """Spaces, forms and particles of a projection of random data with
    advection"""
    mesh = create_mesh(cell_type, 2, dtype, **kwargs)
    W, T, Wbar, entity_map = create_spaces(mesh, k, kt)
    psi0 = dolfinx.fem.Function(W, dtype=dtype)
    psi0.interpolate(lambda x: 1 + np.sin(2 * x[0]) * np.cos(x[1]))
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    field = p.field("psi").data()
    field[:] = np.random.default_rng(7 + mesh.comm.rank).random(field.shape)
    forms = leopart.projection.pde_projection_forms(
        W, T, Wbar, psi0, swirl(mesh), 0.1, theta, 1e-6)
    return (W, T, Wbar), entity_map, forms, p


def assemble_matrix_csr(forms, entity_map, p, Wbar, dtype=np.float64):
    """The system of the flux variable in a MatrixCSR and a vector,
    with ghost contributions sent to their owners"""
    sc = leopart.projection.PDEStaticCondensation(
        compiled(forms, entity_map, dtype), p, p.field("psi"))
    pattern = sc.create_sparsity_pattern()
    pattern.finalize()
    A = dolfinx.la.matrix_csr(pattern, dtype=dtype)
    b = dolfinx.fem.create_vector(Wbar, dtype)
    b.array[:] = 0
    array = b.array
    A_out, b_out = sc.assemble(A, array)
    assert A_out is A
    assert b_out is array
    A.scatter_reverse()
    b.scatter_reverse(dolfinx.la.InsertMode.add)
    return sc, A, b


def on_columns(A, V, x):
    """Owned values of a space on the columns of a matrix, whose ghosts
    are not those of the function space"""
    y = dolfinx.la.vector(A.index_map(1), dtype=x.dtype)
    y.array[:num_owned(V)] = x
    y.scatter_forward()
    return y.array


@pytest.mark.parametrize("theta", [0.5, 1.0])
@pytest.mark.parametrize(("k", "kt"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("cell_type", cell_types)
def test_condensed_matches_monolithic(cell_type, k, kt, theta):
    monolithic = import_monolithic()
    spaces, entity_map, forms, p = random_problem(cell_type, k, kt, theta)
    reference = monolithic.solve(forms, entity_map, p, p.field("psi"))
    solution = solve_condensed(forms, entity_map, p, spaces)
    comm = spaces[0].mesh.comm
    for f, f_ref in zip(solution, reference):
        n = num_owned(f.function_space)
        scale = comm.allreduce(np.abs(f_ref.x.array[:n]).max(initial=0),
                               op=MPI.MAX)
        assert scale > 1e-3
        assert np.abs(f.x.array[:n]
                      - f_ref.x.array[:n]).max(initial=0) < 1e-7 * scale

    # The condensed projection conserves mass too
    psi0 = forms.R.coefficients()[0]
    assert integral(solution[0]) == pytest.approx(integral(psi0), rel=1e-11)


@pytest.mark.parametrize("ghost_mode", [dolfinx.mesh.GhostMode.shared_facet,
                                        dolfinx.mesh.GhostMode.none])
@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.hexahedron])
def test_petsc_matches_matrix_csr(cell_type, ghost_mode):
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    spaces, entity_map, forms, p = random_problem(cell_type, 1, 0, 0.5,
                                                  ghost_mode=ghost_mode)
    Wbar = spaces[2]
    sc, A, b = assemble_matrix_csr(forms, entity_map, p, Wbar)
    n = num_owned(Wbar)

    pattern = sc.create_sparsity_pattern()
    pattern.finalize()
    A_petsc = dolfinx.cpp.la.petsc.create_matrix(Wbar.mesh.comm, pattern)
    A_petsc.zeroEntries()
    b_petsc = dolfinx.fem.petsc.create_vector(Wbar)
    with b_petsc.localForm() as b_local:
        b_local.set(0)
    sc.assemble(A_petsc, b_petsc)
    A_petsc.assemble()
    b_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD,
                        mode=PETSc.ScatterMode.REVERSE)
    scale = np.abs(b.array[:n]).max(initial=1e-300)
    assert np.abs(b_petsc.array_r - b.array[:n]).max(initial=0) < 1e-13 * scale

    # The matrices by their action on a vector
    x, y = A_petsc.createVecs()
    x.array_w[:] = np.random.default_rng(3 + Wbar.mesh.comm.rank).random(n)
    A_petsc.mult(x, y)
    Ax = (A.to_scipy() @ on_columns(A, Wbar, x.array_r))[:n]
    assert np.allclose(y.array_r, Ax, rtol=1e-12, atol=1e-18)
    for obj in (x, y, b_petsc, A_petsc):
        obj.destroy()


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.quadrilateral])
def test_float32_matches_float64(cell_type):
    # The same particles and data in both precisions. The cells'
    # systems are solved in double precision, so the float32 system
    # differs by the rounding of its entries.
    systems = []
    for dtype in (np.float32, np.float64):
        spaces, entity_map, forms, p = random_problem(cell_type, 1, 0, 0.5,
                                                      dtype)
        _, A, b = assemble_matrix_csr(forms, entity_map, p, spaces[2], dtype)
        assert A.data.dtype == dtype
        n = num_owned(spaces[2])
        systems.append((A.to_scipy()[:n].toarray(), b.array[:n]))
    (A32, b32), (A64, b64) = systems
    assert np.abs(A32 - A64).max(initial=0) < 1e-4 * np.abs(A64).max(initial=1)
    assert np.abs(b32 - b64).max(initial=0) < 1e-4 * np.abs(b64).max(initial=1)


def test_other_right_hand_sides():
    # Q and S, which the forms of the projection leave empty
    monolithic = import_monolithic()
    spaces, entity_map, forms, p = random_problem(CellType.triangle, 1, 0,
                                                  0.5)
    W, _, Wbar = spaces
    x, xbar = (ufl.SpatialCoordinate(V.mesh) for V in (W, Wbar))
    forms = forms._replace(
        Q=(1 + x[0]) * ufl.TestFunction(W) * ufl.dx,
        S=1e-6 * xbar[1] * ufl.TestFunction(Wbar) * ufl.dx)
    reference = monolithic.solve(forms, entity_map, p, p.field("psi"))
    solution = solve_condensed(forms, entity_map, p, spaces)
    for f, f_ref in zip(solution, reference):
        n = num_owned(f.function_space)
        assert np.abs(f.x.array[:n] - f_ref.x.array[:n]).max(initial=0) < 1e-7

    # They change the solution
    plain = solve_condensed(forms._replace(Q=None, S=None), entity_map, p,
                            spaces)
    comm = W.mesh.comm
    for f, f_plain in zip(solution, plain):
        assert comm.allreduce(np.abs(f.x.array - f_plain.x.array).max(
            initial=0), op=MPI.MAX) > 1e-3


def test_singular_cell_raises():
    # In a cell without particles, the penalty sees a function on the
    # cell's boundary only, and the constraint sees its mean. A bicubic
    # has four functions that vanish on the boundary.
    spaces, entity_map, forms, p = random_problem(CellType.quadrilateral, 3,
                                                  0, 0.5)
    offsets = p.cell_offsets()
    if len(offsets) > 1 and offsets[1] > offsets[0]:
        p.delete_particles(np.arange(offsets[0], offsets[1], dtype=np.int32))
        with pytest.raises(RuntimeError, match="singular in cell 0"):
            assemble_matrix_csr(forms, entity_map, p, spaces[2])
