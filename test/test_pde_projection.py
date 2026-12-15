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

        # A term zeta (psi - psi0)^2 in the objective holds the
        # projection in the cell
        W = spaces[0]
        psi, w = ufl.TrialFunction(W), ufl.TestFunction(W)
        psi0 = dolfinx.fem.Function(W)
        psi0.interpolate(lambda x: 1 + x[0])
        zeta = 1e-6
        regularised = forms._replace(
            N=forms.N + zeta * psi * w * ufl.dx,
            Q=zeta * psi0 * w * ufl.dx)
        assemble_matrix_csr(regularised, entity_map, p, spaces[2])


def test_small_cells_are_not_singular():
    # The constraint's block scales with a cell's volume over the time
    # step and the particles' with their number, so the multiplier's
    # pivot is small beside the largest entry of a cell's system
    import_monolithic()
    mesh = create_mesh(CellType.tetrahedron, 2)
    mesh.geometry.x[:] *= 1e-4
    W, T, Wbar, entity_map = create_spaces(mesh, 1, 0)
    psi0 = dolfinx.fem.Function(W)
    psi0.interpolate(lambda x: 1 + 1e4 * x[0])
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    p.field("psi").data()[:, 0] = 1 + 1e4 * p.x().data()[:, 0]
    a = dolfinx.fem.Constant(mesh, np.zeros(3))
    forms = leopart.projection.pde_projection_forms(
        W, T, Wbar, psi0, a, 1e-3, 0.5, 1e-6)

    # At rest, the function the particles sample is its own projection
    psi, _, _ = solve_condensed(forms, entity_map, p, (W, T, Wbar))
    n = num_owned(W)
    assert np.abs(psi.x.array[:n] - psi0.x.array[:n]).max(initial=0) < 1e-6


class Advection:
    """Particles carrying a field sampled from a function, advected by
    the swirl on [-1, 1]^2, and the field's PDE-constrained projection,
    statically condensed and solved by MUMPS, from one time step to the
    next. It starts from the local projection of the particles."""

    def __init__(self, cell_type, n, k, dt, sample, np_per_dof=3, beta=1e-6):
        from petsc4py import PETSc

        import dolfinx.fem.petsc
        self.mesh = mesh = create_mesh(cell_type, n)
        W, T, Wbar, entity_map = create_spaces(mesh, k, 0)
        self.a = swirl(mesh)
        self.dt = dt
        self.tableau = pyleopart.tableaus.order3.ssp()
        self.trees = pyleopart.create_relocation_trees(mesh._cpp_object)

        self.p = p = create_particles(
            W, np_per_dof * W.dofmap.dof_layout.num_dofs)
        self.tableau.check_and_create_fields(p)
        p.field("psi").data()[:, 0] = sample(p.x().data().T)

        self.psi0 = dolfinx.fem.Function(W)
        self.psi, self.lam, self.psibar = (
            dolfinx.fem.Function(V) for V in (W, T, Wbar))
        self.project_locally(self.psi)
        forms = leopart.projection.pde_projection_forms(
            W, T, Wbar, self.psi0, self.a, dt, 0.5, beta)
        self.sc = leopart.projection.PDEStaticCondensation(
            compiled(forms, entity_map), p, p.field("psi"))
        pattern = self.sc.create_sparsity_pattern()
        pattern.finalize()
        self.A = dolfinx.cpp.la.petsc.create_matrix(mesh.comm, pattern)
        self.b = dolfinx.fem.petsc.create_vector(Wbar)
        self.ksp = PETSc.KSP().create(mesh.comm)
        self.ksp.setOperators(self.A)
        self.ksp.setType("preonly")
        self.ksp.getPC().setType("lu")
        self.ksp.getPC().setFactorSolverType("mumps")

    def project_locally(self, f):
        pyleopart.transfer_to_function(f._cpp_object, self.p,
                                       self.p.field("psi"))
        f.x.scatter_forward()

    def step(self):
        """Move the particles over a time step, and project"""
        from petsc4py import PETSc
        pyleopart.rk(self.mesh._cpp_object, *self.trees, self.p, self.tableau,
                     lambda t: self.a._cpp_object, 0.0, self.dt)
        self.psi0.x.array[:] = self.psi.x.array
        self.A.zeroEntries()
        with self.b.localForm() as b_local:
            b_local.set(0)
        self.sc.assemble(self.A, self.b)
        self.A.assemble()
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD,
                           mode=PETSc.ScatterMode.REVERSE)
        self.ksp.solve(self.b, self.psibar.x.petsc_vec)
        assert self.ksp.getConvergedReason() > 0
        self.psibar.x.scatter_forward()
        self.sc.backsubstitute(self.psibar, self.psi, self.lam)
        self.psi.x.scatter_forward()

    def reverse(self):
        self.a.x.array[:] *= -1

    def destroy(self):
        for obj in (self.ksp, self.b, self.A):
            obj.destroy()


def bump(x, module=np):
    return 1 + module.sin(module.pi * x[0]) * module.sin(module.pi * x[1])


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.quadrilateral])
def test_conserves_mass_while_advecting(cell_type, k):
    import_monolithic()
    adv = Advection(cell_type, 6, k, 0.05, bump, np_per_dof=6)
    mass0 = integral(adv.psi)
    assert mass0 == pytest.approx(4.0, rel=0.05)
    local = dolfinx.fem.Function(adv.psi.function_space)
    drift, local_drift = 0.0, 0.0
    for _ in range(12):
        adv.step()
        drift = max(drift, abs(integral(adv.psi) - mass0))
        adv.project_locally(local)
        local_drift = max(local_drift, abs(integral(local) - mass0))
    adv.destroy()

    # To rounding, where the local projection of the same particles
    # does not conserve
    assert drift < 1e-12 * mass0
    assert local_drift > 1e-6 * mass0


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("cell_type", cell_types)
def test_matches_local_projection_when_constraint_is_inactive(cell_type, k):
    # Without advection, and from the local projection of the same
    # data, the constraint holds for the local projection, which
    # minimises the distance to the particles. The penalty moves the
    # constrained projection from it by a multiple of beta.
    import_monolithic()
    mesh = create_mesh(cell_type, 2)
    W, T, Wbar, entity_map = create_spaces(mesh, k, 0)
    p = create_particles(W, 3 * W.dofmap.dof_layout.num_dofs)
    field = p.field("psi").data()
    field[:] = np.random.default_rng(11 + mesh.comm.rank).random(field.shape)
    psi0 = dolfinx.fem.Function(W)
    pyleopart.transfer_to_function(psi0._cpp_object, p, p.field("psi"))

    a = dolfinx.fem.Constant(mesh, np.zeros(mesh.geometry.dim))
    comm = mesh.comm
    n = num_owned(W)
    for beta in (1e-6, 1e-8):
        forms = leopart.projection.pde_projection_forms(
            W, T, Wbar, psi0, a, 0.1, 0.5, beta)
        psi, lam, _ = solve_condensed(forms, entity_map, p, (W, T, Wbar))
        assert comm.allreduce(
            np.abs(psi.x.array[:n] - psi0.x.array[:n]).max(initial=0),
            op=MPI.MAX) < 100 * beta
        assert comm.allreduce(np.abs(lam.x.array).max(initial=0),
                              op=MPI.MAX) < 10 * beta


@pytest.mark.parametrize(("k", "sizes", "dt_power"),
                         [(1, (8, 16), 1.0), (2, (4, 8), 1.5)])
def test_convergence(k, sizes, dt_power):
    # The swirl turns the field and is reversed half way, which returns
    # it to where it started. The error of the projection is then of
    # order k + 1 in the cell size, with the time step small enough for
    # the error of the particles' positions to stay below it.
    import_monolithic()
    t_max = 2.0
    errors = []
    for n in sizes:
        num_steps = 2 * int(np.ceil(0.5 * t_max / (0.4 * (2 / n) ** dt_power)))
        adv = Advection(CellType.triangle, n, k, t_max / num_steps, bump,
                        np_per_dof=6)
        mass0 = integral(adv.psi)
        for step in range(num_steps):
            if step == num_steps // 2:
                adv.reverse()
            adv.step()
        assert integral(adv.psi) == pytest.approx(mass0, rel=1e-12)

        x = ufl.SpatialCoordinate(adv.mesh)
        error = dolfinx.fem.form(
            (adv.psi - bump(x, ufl)) ** 2
            * ufl.dx(metadata={"quadrature_degree": 2 * k + 4}))
        errors.append(np.sqrt(adv.mesh.comm.allreduce(
            dolfinx.fem.assemble_scalar(error), op=MPI.SUM)))
        adv.destroy()
    rate = np.log(errors[0] / errors[1]) / np.log(sizes[1] / sizes[0])
    assert rate > k + 0.8
