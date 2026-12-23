# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from helpers.common import create_mesh, parts, smooth_function
from helpers.quadrature import quadrature_particles

import basix.ufl
import dolfinx
import leopart
import ufl

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]


def create_particles(mesh, np_per_cell, properties):
    """Particles filling a mesh, with properties of the given value shapes
    and of the dtype of the mesh's geometry, holding random values"""
    x, c = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = leopart.Particles(mesh.comm, x, c)
    rng = np.random.default_rng(7 + mesh.comm.rank)
    for name, shape in properties.items():
        p.add_property(name, list(shape))
        data = p.property(name).array
        data[:] = rng.random(data.shape)
    return p


def test_coefficient_of_a_property():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    p = create_particles(mesh, 3, {"s": (), "v": (2,)})
    for name, shape in (("s", ()), ("v", (2,))):
        c = p.property(name).coefficient(mesh)
        assert isinstance(c, leopart.forms.ParticleCoefficient)
        assert c.particles is p
        assert c.name == name
        assert c.ufl_shape == shape
        assert c.ufl_domain() is mesh.ufl_domain()

    # In a form it is the property, as it is at the assembly
    s = p.property("s")
    M = leopart.forms.form(
        s.coefficient(mesh) * leopart.forms.particle_measure(mesh, p))
    for _ in range(2):
        total = mesh.comm.allreduce(s.array.sum(), op=MPI.SUM)
        assert np.isclose(mesh.comm.allreduce(
            leopart.forms.assemble_scalar(M), op=MPI.SUM), total)
        s.array[:] *= 2


@pytest.mark.parametrize("cell_type", cell_types)
def test_measure_and_coefficient(cell_type):
    mesh = create_mesh(cell_type, np.float64, 2)
    gdim = mesh.geometry.dim
    p = create_particles(mesh, 3, {"s": (1,), "v": (gdim,),
                                   "t": (gdim, gdim)})
    dp = leopart.forms.particle_measure(mesh, p)
    s = leopart.forms.ParticleCoefficient(mesh, p, "s")
    v = leopart.forms.ParticleCoefficient(mesh, p, "v")
    t = leopart.forms.ParticleCoefficient(mesh, p, "t")
    assert s.ufl_shape == ()
    assert v.ufl_shape == (gdim,)
    assert t.ufl_shape == (gdim, gdim)
    assert s.particles is p
    assert s.name == "s"

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = s * ufl.inner(ufl.dot(t, u), w) * dp
    L = ufl.inner(v, w) * dp
    for form, coefficients in ((a, [s, t]), (L, [v])):
        integral, = form.integrals()
        assert integral.integral_type() == "custom"
        assert integral.subdomain_data() is p
        assert list(form.coefficients()) == coefficients

    # A form in particle coefficients is differentiated as any other
    uh = dolfinx.fem.Function(V)
    F = s * ufl.inner(uh - v, uh - v) * dp
    J = ufl.algorithms.expand_derivatives(
        ufl.derivative(ufl.derivative(F, uh, w), uh, u))
    assert len(J.arguments()) == 2
    assert list(J.coefficients()) == [s]


def test_unknown_property():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    p = create_particles(mesh, 3, {})
    with pytest.raises(IndexError):
        leopart.forms.ParticleCoefficient(mesh, p, "missing")


def eval_at_particles(f, p):
    """The function at the particles' positions, evaluated by DOLFINx
    point by point, in double precision. Of a mixed space, the values
    of its parts, one part after another."""
    x = p.x().array
    x3 = np.zeros((x.shape[0], 3), dtype=x.dtype)
    x3[:, :x.shape[1]] = x
    cells = p.particle_to_cell()
    return np.hstack([
        g.eval(x3, cells).astype(np.float64).reshape(x.shape[0], -1)
        for g in parts(f)])


def create_mixed_space(mesh, kind):
    """A mixed space: of a vector and a scalar space of different
    bases, of spaces that share a basis with one between them that does
    not, or of a mixed space and a space"""
    cell, dtype = mesh.basix_cell(), mesh.geometry.x.dtype
    gdim = mesh.geometry.dim

    def element(family, degree, shape=None):
        return basix.ufl.element(family, cell, degree, shape=shape,
                                 dtype=dtype)

    taylor_hood = [element("Lagrange", 2, (gdim,)), element("Lagrange", 1)]
    elements = {
        "taylor-hood": taylor_hood,
        "shared basis": [element("Lagrange", 1), element("DG", 1, (2,)),
                         element("Lagrange", 1, (2,))],
        "nested": [basix.ufl.mixed_element(taylor_hood),
                   element("DG", 1, (2,))]}[kind]
    return dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element(elements))


def num_owned(V):
    return V.dofmap.index_map.size_local * V.dofmap.index_map_bs


def create_matrix(V0, V1):
    """A matrix that couples the DoFs of V0 with those of V1, of the
    same value shape, in each cell"""
    u, v = ufl.TrialFunction(V1), ufl.TestFunction(V0)
    return dolfinx.fem.create_matrix(dolfinx.fem.form(
        ufl.inner(u, v) * ufl.dx, dtype=V0.mesh.geometry.x.dtype))


def assemble_matrix(a, bcs=None, diag=1.0):
    A = create_matrix(*a.function_spaces)
    assert leopart.forms.assemble_matrix(A, a, bcs, diag) is A
    A.scatter_reverse()
    return A


def assemble_vector(L):
    b = dolfinx.fem.create_vector(L.function_spaces[0], L.dtype)
    array = b.array
    array[:] = 0
    assert leopart.forms.assemble_vector(array, L) is array
    b.scatter_reverse(dolfinx.la.InsertMode.add)
    return b


def assemble_scalar(M):
    comm = M.function_spaces[0].mesh.comm if M.rank else MPI.COMM_WORLD
    return comm.allreduce(leopart.forms.assemble_scalar(M), op=MPI.SUM)


def action(A, v, u):
    """v^T A u for functions v of the test and u of the trial space"""
    V0, V1 = v.function_space, u.function_space
    x = dolfinx.la.vector(A.index_map(1), V1.dofmap.index_map_bs,
                          dtype=u.x.array.dtype)
    x.array[:num_owned(V1)] = u.x.array[:num_owned(V1)]
    x.scatter_forward()
    n = num_owned(V0)
    Au = (A.to_scipy() @ x.array)[:n].astype(np.float64)
    return V0.mesh.comm.allreduce(v.x.array[:n] @ Au, op=MPI.SUM)


def dot(b, v):
    """v^T b for a function v of the test space"""
    n = num_owned(v.function_space)
    return v.function_space.mesh.comm.allreduce(
        v.x.array[:n].astype(np.float64) @ b.array[:n].astype(np.float64),
        op=MPI.SUM)


def particle_sum(comm, values):
    return comm.allreduce(np.sum(values, dtype=np.float64), op=MPI.SUM)


def rtol(dtype):
    return 2000 * np.finfo(dtype).eps


@pytest.mark.parametrize("deform", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
@pytest.mark.parametrize("element", [("Lagrange", 1), ("Lagrange", 2),
                                     ("DG", 2), ("Lagrange", 2, (2,)),
                                     ("DG", 1, (3,))])
def test_matches_mass_matrix_and_load_vector(element, cell_type, dtype,
                                             deform):
    mesh = create_mesh(cell_type, dtype, 3, deform)
    V = dolfinx.fem.functionspace(mesh, element)
    p = create_particles(mesh, 2 * V.dofmap.dof_layout.num_dofs,
                         {"v": V.value_shape or (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    v_p = leopart.forms.ParticleCoefficient(mesh, p, "v")
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    A = assemble_matrix(leopart.forms.form(ufl.inner(u, v) * dp))
    b = assemble_vector(leopart.forms.form(ufl.inner(v_p, v) * dp))

    A_ref = create_matrix(V, V)
    leopart.forms.assemble_matrix(A_ref, leopart.forms.mass_form(V, p))
    A_ref.scatter_reverse()
    b_ref = dolfinx.fem.create_vector(V, dtype)
    b_ref.array[:] = 0
    leopart.forms.assemble_vector(
        b_ref.array, leopart.forms.load_form(V, p, p.property("v")))
    b_ref.scatter_reverse(dolfinx.la.InsertMode.add)

    eps = np.finfo(dtype).eps
    assert np.allclose(A.data, A_ref.data, rtol=0,
                       atol=20 * eps * np.abs(A_ref.data).max(initial=0))
    assert np.allclose(b.array, b_ref.array, rtol=0,
                       atol=20 * eps * np.abs(b_ref.array).max(initial=0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_weights_tensors_functions_and_constants(cell_type, dtype):
    # Blocks coupled by a tensor property, a weight, a function of another
    # space and constants, against DOLFINx's evaluation of the functions
    # at the particles
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,)))
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p = create_particles(mesh, 12, {"m": (1,), "v": (gdim,),
                                    "t": (gdim, gdim)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    v_p = leopart.forms.ParticleCoefficient(mesh, p, "v")
    t_p = leopart.forms.ParticleCoefficient(mesh, p, "t")
    rho = smooth_function(Q, 2)
    k = dolfinx.fem.Constant(mesh, dtype(1.5))
    e = dolfinx.fem.Constant(mesh, np.arange(1, gdim + 1, dtype=dtype))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(
        k * m_p * ufl.exp(-rho) * ufl.inner(ufl.dot(t_p, u), v) * dp)
    L = leopart.forms.form(
        ufl.dot(e, v_p) * ufl.dot(v_p, v) * dp + rho * ufl.dot(e, v) * dp)
    w0, w1 = smooth_function(V, 0), smooth_function(V, 1)
    M = leopart.forms.form(
        m_p * ufl.dot(w0, ufl.dot(t_p, w1)) * dp)

    m, vp, tp = (p.property(name).array.astype(np.float64)
                 for name in ("m", "v", "t"))
    tp = tp.reshape(-1, gdim, gdim)
    w0_p, w1_p = eval_at_particles(w0, p), eval_at_particles(w1, p)
    rho_p = eval_at_particles(rho, p)[:, 0]
    t_w1 = np.einsum("pij,pj->pi", tp, w1_p)
    ev = np.arange(1, gdim + 1)

    exact = particle_sum(comm, 1.5 * m[:, 0] * np.exp(-rho_p)
                         * np.sum(t_w1 * w0_p, axis=1))
    assert action(assemble_matrix(a), w0, w1) == pytest.approx(
        exact, rel=rtol(dtype))

    exact = particle_sum(comm, (vp @ ev) * np.sum(vp * w0_p, axis=1)
                         + rho_p * (w0_p @ ev))
    assert dot(assemble_vector(L), w0) == pytest.approx(
        exact, rel=rtol(dtype))

    exact = particle_sum(comm, m[:, 0] * np.sum(w0_p * t_w1, axis=1))
    assert assemble_scalar(M) == pytest.approx(exact, rel=rtol(dtype))

    # Constants are read at each assembly
    k.value = 3.0
    assert action(assemble_matrix(a), w0, w1) == pytest.approx(
        2 * particle_sum(comm, 1.5 * m[:, 0] * np.exp(-rho_p)
                         * np.sum(t_w1 * w0_p, axis=1)), rel=rtol(dtype))


@pytest.mark.parametrize(("dtype", "degree"), [
    (np.float32, 1), (np.float64, 1), (np.float64, 2)])
@pytest.mark.parametrize("cell_type", cell_types)
def test_spatial_coordinate(cell_type, dtype, degree):
    # The coordinate is the particle's position, against sums written
    # with the positions, on straight cells and on curved cells with a
    # geometry of degree 2
    mesh = create_mesh(cell_type, dtype, 3, degree > 1, degree)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,)))
    p = create_particles(mesh, 12, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    x = ufl.SpatialCoordinate(mesh)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form((1 + ufl.dot(x, x)) * ufl.inner(u, v) * dp)
    L = leopart.forms.form(m_p * ufl.sin(x[0]) * ufl.dot(x, v) * dp)
    M = leopart.forms.form(m_p * x[gdim - 1] * dp)

    def matrix():
        # A matrix from the particle form, so that no form of DOLFINx's
        # is compiled for each geometry
        A = leopart.forms.create_matrix(a)
        leopart.forms.assemble_matrix(A, a)
        A.scatter_reverse()
        return A

    def sums():
        xp = p.x().array[:, :gdim].astype(np.float64)
        m = p.property("m").array[:, 0].astype(np.float64)
        w0_p, w1_p = eval_at_particles(w0, p), eval_at_particles(w1, p)
        return (
            particle_sum(comm, (1 + np.sum(xp**2, axis=1))
                         * np.sum(w0_p * w1_p, axis=1)),
            particle_sum(comm, m * np.sin(xp[:, 0])
                         * np.sum(xp * w0_p, axis=1)),
            particle_sum(comm, m * xp[:, -1]))

    w0, w1 = smooth_function(V, 0), smooth_function(V, 1)
    exact = sums()
    assert action(matrix(), w0, w1) == pytest.approx(
        exact[0], rel=rtol(dtype))
    assert dot(assemble_vector(L), w0) == pytest.approx(
        exact[1], rel=rtol(dtype))
    assert assemble_scalar(M) == pytest.approx(exact[2], rel=rtol(dtype))

    # The positions are read at each assembly: move each particle
    # towards the midpoint of its cell, which it stays in where the
    # cell is convex
    if degree > 1:
        return
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local
    midpoints = dolfinx.mesh.compute_midpoints(
        mesh, tdim, np.arange(num_cells, dtype=np.int32))
    xp = p.x().array[:, :gdim]
    xp += 0.5 * (midpoints[p.particle_to_cell(), :gdim] - xp)
    moved = sums()
    assert action(matrix(), w0, w1) == pytest.approx(
        moved[0], rel=rtol(dtype))
    assert dot(assemble_vector(L), w0) == pytest.approx(
        moved[1], rel=rtol(dtype))
    assert assemble_scalar(M) == pytest.approx(moved[2], rel=rtol(dtype))


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.hexahedron])
def test_test_and_trial_spaces_of_different_blocks(cell_type):
    # In PETSc matrices: DOLFINx's MatrixCSR has one block size
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(cell_type, np.float64, 3)
    comm = mesh.comm
    gdim = mesh.geometry.dim
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,)))
    Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    p = create_particles(mesh, 12, {"v": (gdim,)})
    dp = leopart.forms.particle_measure(mesh, p)
    v_p = leopart.forms.ParticleCoefficient(mesh, p, "v")
    e = ufl.as_vector([1.0] * gdim)
    w, r = smooth_function(V, 0), smooth_function(Q, 1)
    exact = particle_sum(comm, eval_at_particles(r, p)[:, 0] * np.sum(
        p.property("v").array * eval_at_particles(w, p), axis=1))

    # (test, trial) in (V, Q) and in (Q, V)
    for test, trial in ((w, r), (r, w)):
        V0, V1 = test.function_space, trial.function_space
        q, v = ufl.TrialFunction(V1), ufl.TestFunction(V0)
        q_v = q * v if V0 is V else v * q
        A = dolfinx.fem.petsc.create_matrix(dolfinx.fem.form(
            ufl.dot(e, q_v) * ufl.dx))
        leopart.forms.assemble_matrix(
            A, leopart.forms.form(ufl.dot(v_p, q_v) * dp))
        A.assemble()
        x, y = A.createVecs()
        x.array_w[:] = trial.x.array[:num_owned(V1)]
        A.mult(x, y)
        value = comm.allreduce(
            test.x.array[:num_owned(V0)] @ y.array_r, op=MPI.SUM)
        assert value == pytest.approx(exact, rel=1e-12)
        for obj in (x, y, A):
            obj.destroy()


def test_symmetric_tensor_space():
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    comm = mesh.comm
    S = dolfinx.fem.functionspace(mesh, basix.ufl.element(
        "Lagrange", mesh.basix_cell(), 1, shape=(2, 2), symmetry=True))
    p = create_particles(mesh, 6, {"t": (2, 2)})
    dp = leopart.forms.particle_measure(mesh, p)
    t_p = leopart.forms.ParticleCoefficient(mesh, p, "t")
    s, r = ufl.TrialFunction(S), ufl.TestFunction(S)
    A = assemble_matrix(leopart.forms.form(ufl.inner(s, r) * dp))
    b = assemble_vector(leopart.forms.form(ufl.inner(t_p, r) * dp))

    def tensor(x, shift):
        return np.stack([x[0] + shift, x[0] * x[1], x[0] * x[1],
                         1 - x[1] + shift])
    w0, w1 = dolfinx.fem.Function(S), dolfinx.fem.Function(S)
    w0.interpolate(lambda x: tensor(x, 0))
    w1.interpolate(lambda x: tensor(x, 1))
    w0_p, w1_p = eval_at_particles(w0, p), eval_at_particles(w1, p)
    assert action(A, w0, w1) == pytest.approx(
        particle_sum(comm, w0_p * w1_p), rel=1e-12)
    assert dot(b, w0) == pytest.approx(
        particle_sum(comm, p.property("t").array.reshape(w0_p.shape) * w0_p),
        rel=1e-12)


def test_derivatives_of_a_functional():
    # The least squares misfit of a function to a weighted property, its
    # residual and its Jacobian
    mesh = create_mesh(CellType.quadrilateral, np.float64, 3, deform=True)
    comm = mesh.comm
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    p = create_particles(mesh, 12, {"m": (1,), "phi": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    phi_p = leopart.forms.ParticleCoefficient(mesh, p, "phi")
    uh = smooth_function(V, 0)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    misfit = m_p * (uh - phi_p)**2 * dp
    residual = ufl.derivative(misfit, uh, v)
    jacobian = ufl.derivative(residual, uh, u)

    m, phi = (p.property(name).array[:, 0] for name in ("m", "phi"))
    w0, w1 = smooth_function(V, 1), smooth_function(V, 2)
    uh_p, w0_p, w1_p = (eval_at_particles(f, p)[:, 0] for f in (uh, w0, w1))
    assert assemble_scalar(leopart.forms.form(misfit)) == pytest.approx(
        particle_sum(comm, m * (uh_p - phi)**2), rel=1e-12)
    assert dot(assemble_vector(leopart.forms.form(residual)), w0) \
        == pytest.approx(particle_sum(comm, 2 * m * (uh_p - phi) * w0_p),
                         rel=1e-11)
    assert action(assemble_matrix(leopart.forms.form(jacobian)), w0, w1) \
        == pytest.approx(particle_sum(comm, 2 * m * w0_p * w1_p), rel=1e-12)


def test_particles_are_read_at_each_assembly():
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    comm = mesh.comm
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(mesh, 6, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(m_p * u * v * dp)
    L = leopart.forms.form(m_p * v * dp)
    M = leopart.forms.form(m_p * dp)
    n = num_owned(V)

    def sums():
        # The basis sums to one
        return (comm.allreduce(assemble_matrix(a).to_scipy()[:n].sum(),
                               op=MPI.SUM),
                comm.allreduce(assemble_vector(L).array[:n].sum(),
                               op=MPI.SUM),
                assemble_scalar(M))

    assert sums() == pytest.approx(
        3 * [particle_sum(comm, p.property("m").array)])

    # Every other particle deleted, a cell emptied, and the property
    # changed
    num_local = p.property("m").array.shape[0]
    p.delete_particles(np.arange(0, num_local, 2, dtype=np.int32))
    offsets = p.cell_offsets()
    if len(offsets) > 1:
        p.delete_particles(np.arange(offsets[0], offsets[1], dtype=np.int32))
    p.property("m").array[:] = 2.0
    num_remaining = comm.allreduce(p.property("m").array.shape[0], op=MPI.SUM)
    assert sums() == pytest.approx(3 * [2 * num_remaining])


def test_boundary_conditions_and_petsc():
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(CellType.triangle, np.float64, 4)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(mesh, 6, {"m": (1,), "phi": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    phi_p = leopart.forms.ParticleCoefficient(mesh, p, "phi")
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(m_p * u * v * dp)
    L = leopart.forms.form(m_p * phi_p * v * dp)

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, facets)
    bc = dolfinx.fem.dirichletbc(0.0, dofs, V)
    A, b = assemble_matrix(a, [bc], diag=0.25), assemble_vector(L)
    n = num_owned(V)

    a_dx = dolfinx.fem.form(u * v * ufl.dx)
    A_petsc = dolfinx.fem.petsc.create_matrix(a_dx)
    assert leopart.forms.assemble_matrix(A_petsc, a, [bc], diag=0.25) \
        is A_petsc
    A_petsc.assemble()
    b_petsc = dolfinx.fem.petsc.create_vector(V)
    with b_petsc.localForm() as b_local:
        b_local.set(0)
    assert leopart.forms.assemble_vector(b_petsc, L) is b_petsc
    b_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD,
                        mode=PETSc.ScatterMode.REVERSE)
    assert np.allclose(b_petsc.array_r, b.array[:n], rtol=1e-13, atol=1e-14)

    w = smooth_function(V, 0)
    x = dolfinx.la.vector(A.index_map(1), dtype=np.float64)
    x.array[:n] = w.x.array[:n]
    x.scatter_forward()
    Aw = (A.to_scipy() @ x.array)[:n]
    x_petsc, y_petsc = A_petsc.createVecs()
    x_petsc.array_w[:] = w.x.array[:n]
    A_petsc.mult(x_petsc, y_petsc)
    assert np.allclose(y_petsc.array_r, Aw, rtol=1e-12, atol=1e-13)

    # diag is on the diagonal of the DoFs with a boundary condition
    owned_bc = dofs[dofs < n]
    assert np.allclose(A_petsc.getDiagonal().array_r[owned_bc], 0.25)
    for obj in (x_petsc, y_petsc, b_petsc, A_petsc):
        obj.destroy()


@pytest.mark.parametrize("alpha", [1.0, -0.5])
@pytest.mark.parametrize("with_x0", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degree", [1, 2])
def test_lifting(degree, dtype, with_x0, alpha):
    mesh = create_mesh(CellType.quadrilateral, dtype, 4, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", degree))
    p = create_particles(mesh, 8, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(m_p * u * v * dp)

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, facets)
    g = smooth_function(V, 0)
    bc = dolfinx.fem.dirichletbc(g, dofs)
    x0 = smooth_function(V, 1) if with_x0 else None

    b = dolfinx.fem.create_vector(V, dtype)
    b.array[:] = 0
    array = b.array
    assert leopart.forms.apply_lifting(
        array, a, [bc], None if x0 is None else x0.x.array, alpha) is array
    b.scatter_reverse(dolfinx.la.InsertMode.add)

    # By hand: the matrix without boundary conditions on alpha (g - x0)
    # at the DoFs with a boundary condition and zero at the others
    z = dolfinx.fem.Function(V, dtype=dtype)
    z.x.array[dofs] = alpha * g.x.array[dofs]
    if with_x0:
        z.x.array[dofs] -= alpha * x0.x.array[dofs]
    A = assemble_matrix(a)
    x = dolfinx.la.vector(A.index_map(1), dtype=dtype)
    n = num_owned(V)
    x.array[:n] = z.x.array[:n]
    x.scatter_forward()
    expected = -(A.to_scipy() @ x.array)[:n]
    assert mesh.comm.allreduce(np.abs(expected).max(), op=MPI.MAX) > 0.01
    assert np.allclose(b.array[:n], expected, rtol=rtol(dtype),
                       atol=rtol(dtype))


def test_lifting_petsc_and_mass_matrix():
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(CellType.triangle, np.float64, 4)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    p = create_particles(mesh, 8, {})
    dp = leopart.forms.particle_measure(mesh, p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(u * v * dp)

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, facets)
    bc = dolfinx.fem.dirichletbc(smooth_function(V, 0), dofs)
    x0 = smooth_function(V, 1)
    n = num_owned(V)

    def lift(apply):
        b = dolfinx.fem.create_vector(V, np.float64)
        b.array[:] = 0
        array = b.array
        assert apply(array, x0.x.array) is array
        b.scatter_reverse(dolfinx.la.InsertMode.add)
        return b.array[:n]

    def lift_petsc(apply):
        b = dolfinx.fem.petsc.create_vector(V)
        with b.localForm() as b_local:
            b_local.set(0)
        assert apply(b, x0.x.petsc_vec) is b
        b.ghostUpdate(addv=PETSc.InsertMode.ADD,
                      mode=PETSc.ScatterMode.REVERSE)
        values = b.array_r.copy()
        b.destroy()
        return values

    def forms_lifting(b, x0):
        return leopart.forms.apply_lifting(b, a, [bc], x0, 0.5)

    def mass_lifting(b, x0):
        return leopart.forms.apply_lifting(
            b, leopart.forms.mass_form(V, p), [bc], x0, 0.5)

    reference = lift(forms_lifting)
    assert mesh.comm.allreduce(np.abs(reference).max(), op=MPI.MAX) > 0.01
    for values in (lift_petsc(forms_lifting), lift(mass_lifting),
                   lift_petsc(mass_lifting)):
        assert np.allclose(values, reference, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("element", [("Lagrange", 1), ("Lagrange", 2, (2,)),
                                     ("DG", 1)])
def test_create_matrix(element, dtype):
    mesh = create_mesh(CellType.triangle, dtype, 4)
    V = dolfinx.fem.functionspace(mesh, element)
    p = create_particles(mesh, 8, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    f = smooth_function(V, 0)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(
        m_p * (1 + ufl.inner(f, f)) * ufl.inner(u, v) * dp)

    # The sparsity pattern is that of a mass form on the space
    A = leopart.forms.create_matrix(a)
    A_ref = create_matrix(V, V)
    assert A.data.dtype == dtype
    assert A.block_size == A_ref.block_size
    assert np.array_equal(A.indptr, A_ref.indptr)
    assert np.array_equal(A.indices, A_ref.indices)
    assert not A.data.any()

    leopart.forms.assemble_matrix(A, a)
    A.scatter_reverse()
    leopart.forms.assemble_matrix(A_ref, a)
    A_ref.scatter_reverse()
    assert np.abs(A.data).max() > 0.01
    assert np.array_equal(A.data, A_ref.data)


def test_create_matrix_petsc():
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(CellType.quadrilateral, np.float64, 4, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    p = create_particles(mesh, 8, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(m_p * u * v * dp)
    a_dx = dolfinx.fem.form(u * v * ufl.dx)

    # A form over cells on the same space is assembled into it too
    A = leopart.forms.create_matrix_petsc(a)
    A_ref = dolfinx.fem.petsc.create_matrix(a_dx)
    x = smooth_function(V, 0).x.petsc_vec
    y, y_ref = A.createVecLeft(), A_ref.createVecLeft()
    for B, z in ((A, y), (A_ref, y_ref)):
        leopart.forms.assemble_matrix(B, a)
        dolfinx.fem.petsc.assemble_matrix(B, a_dx)
        B.assemble()
        B.mult(x, z)
    assert A.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_allocated"] \
        == A_ref.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_allocated"]
    assert y_ref.norm() > 0.01
    assert np.allclose(y.array_r, y_ref.array_r, rtol=1e-12, atol=1e-13)

    A_baij = leopart.forms.create_matrix_petsc(a, "baij")
    assert A_baij.getType() in ("seqbaij", "mpibaij")
    for obj in (A, A_ref, A_baij, y, y_ref):
        obj.destroy()


def test_rejected_forms():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(mesh, 3, {"s": (1,)})
    other = create_particles(mesh, 3, {"s": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    with pytest.raises(ValueError, match="particle_measure"):
        leopart.forms.form(u * v * dp + u * v * ufl.dx)
    with pytest.raises(ValueError, match="particle_measure"):
        leopart.forms.form(
            u * v * dp + u * v * leopart.forms.particle_measure(mesh, other))
    with pytest.raises(ValueError, match="particle_measure"):
        leopart.forms.form(u * v * ufl.Measure("dc", domain=mesh))
    with pytest.raises(ValueError, match="geometric"):
        leopart.forms.form(ufl.CellVolume(mesh) * v * dp)
    with pytest.raises(TypeError, match="ParticleCoefficient"):
        leopart.forms.form(
            leopart.forms.ParticleCoefficient(mesh, other, "s") * v * dp)
    with pytest.raises(ValueError, match="form's mesh"):
        leopart.forms.form(
            ufl.SpatialCoordinate(
                create_mesh(CellType.triangle, np.float64, 2))[0] * v * dp)

    # Derivatives other than first derivatives of the arguments
    s_p = leopart.forms.ParticleCoefficient(mesh, p, "s")
    f = dolfinx.fem.Function(V)
    with pytest.raises(ValueError, match="second derivatives"):
        leopart.forms.form(ufl.div(ufl.grad(u)) * v * dp)
    for derivative in (ufl.grad(s_p)[0], ufl.div(s_p * ufl.as_vector([f, u])),
                       ufl.nabla_grad(s_p * f)[1], (2 * s_p).dx(0)):
        with pytest.raises(ValueError, match="ParticleCoefficient has no"):
            leopart.forms.form(derivative * v * dp)

    # Forms without integrals: of a zero integrand, and the derivative
    # with respect to a function that the form does not depend on
    with pytest.raises(ValueError, match="empty"):
        leopart.forms.form(0 * v * dp)
    with pytest.raises(ValueError, match="empty"):
        leopart.forms.form(
            ufl.derivative(s_p * dp, dolfinx.fem.Function(V), v))


@pytest.mark.parametrize("kind", ["taylor-hood", "nested"])
def test_function_of_mixed_space(kind):
    # The function, its parts from ufl.split and its subfunctions
    mesh = create_mesh(CellType.triangle, np.float64, 3, deform=True)
    comm = mesh.comm
    W = create_mixed_space(mesh, kind)
    p = create_particles(mesh, 4, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    w = smooth_function(W, 0)
    m, w_p = p.property("m").array[:, 0], eval_at_particles(w, p)

    split = ufl.split(w)
    u, q = split[:2] if kind == "taylor-hood" else ufl.split(split[0])
    for expression, values in (
            (w[2], w_p[:, 2]), (q, w_p[:, 2]), (u[1], w_p[:, 1]),
            (m_p * ufl.dot(u, u) * q,
             m * np.sum(w_p[:, :2]**2, axis=1) * w_p[:, 2]),
            (ufl.dot(w, w), np.sum(w_p**2, axis=1)),
            (w.sub(0)[1] * w[2], w_p[:, 1] * w_p[:, 2])):
        M = leopart.forms.form(expression * dp)
        assert assemble_scalar(M) == pytest.approx(
            particle_sum(comm, values), rel=1e-12)


@pytest.mark.parametrize(("kind", "cell_type", "dtype"), [
    ("taylor-hood", CellType.triangle, np.float64),
    ("taylor-hood", CellType.hexahedron, np.float32),
    ("shared basis", CellType.quadrilateral, np.float64),
    ("nested", CellType.tetrahedron, np.float64)])
def test_mixed_space(kind, cell_type, dtype):
    # Every component coupled with every other by a tensor property
    mesh = create_mesh(cell_type, dtype, 2, deform=True)
    comm = mesh.comm
    W = create_mixed_space(mesh, kind)
    size = W.value_size
    p = create_particles(mesh, 10, {"m": (1,), "v": (size,),
                                    "t": (size, size)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    v_p = leopart.forms.ParticleCoefficient(mesh, p, "v")
    t_p = leopart.forms.ParticleCoefficient(mesh, p, "t")
    u, v = ufl.TrialFunction(W), ufl.TestFunction(W)
    a = leopart.forms.form(m_p * ufl.inner(ufl.dot(t_p, u), v) * dp)
    L = leopart.forms.form(ufl.inner(v_p, v) * dp)
    A = leopart.forms.assemble_matrix(leopart.forms.create_matrix(a), a)
    A.scatter_reverse()
    b = assemble_vector(L)

    w0, w1 = smooth_function(W, 0), smooth_function(W, 1)
    w0_p, w1_p = eval_at_particles(w0, p), eval_at_particles(w1, p)
    m = p.property("m").array[:, 0].astype(np.float64)
    t = p.property("t").array.astype(np.float64).reshape(-1, size, size)
    assert action(A, w0, w1) == pytest.approx(particle_sum(
        comm, m * np.einsum("pi,pij,pj->p", w0_p, t, w1_p)), rel=rtol(dtype))
    assert dot(b, w0) == pytest.approx(particle_sum(
        comm, p.property("v").array * w0_p), rel=rtol(dtype))


def test_subspaces_of_mixed_space():
    # Arguments of the subspaces, into the matrix and the vector of the
    # mixed space
    mesh = create_mesh(CellType.quadrilateral, np.float64, 3, deform=True)
    comm = mesh.comm
    W = create_mixed_space(mesh, "taylor-hood")
    p = create_particles(mesh, 10, {"v": (2,)})
    dp = leopart.forms.particle_measure(mesh, p)
    v_p = leopart.forms.ParticleCoefficient(mesh, p, "v")
    u, v = ufl.TrialFunction(W.sub(0)), ufl.TestFunction(W.sub(0))
    q = ufl.TrialFunction(W.sub(1))

    w0, w1 = smooth_function(W, 0), smooth_function(W, 1)
    w0_p, w1_p = eval_at_particles(w0, p), eval_at_particles(w1, p)
    v_data = p.property("v").array
    full = ufl.inner(ufl.TrialFunction(W), ufl.TestFunction(W)) * ufl.dx
    for form, values in (
            (ufl.inner(u, v) * dp, np.sum(w0_p[:, :2] * w1_p[:, :2], axis=1)),
            (q * ufl.dot(v_p, v) * dp,
             w1_p[:, 2] * np.sum(v_data * w0_p[:, :2], axis=1))):
        A = dolfinx.fem.create_matrix(dolfinx.fem.form(full))
        leopart.forms.assemble_matrix(A, leopart.forms.form(form))
        A.scatter_reverse()
        assert action(A, w0, w1) == pytest.approx(
            particle_sum(comm, values), rel=1e-12)

    b = dolfinx.fem.create_vector(W, np.float64)
    b.array[:] = 0
    leopart.forms.assemble_vector(
        b.array, leopart.forms.form(ufl.dot(v_p, v) * dp))
    b.scatter_reverse(dolfinx.la.InsertMode.add)
    assert dot(b, w0) == pytest.approx(
        particle_sum(comm, v_data * w0_p[:, :2]), rel=1e-12)


def test_derivatives_with_respect_to_function_of_mixed_space():
    mesh = create_mesh(CellType.triangle, np.float64, 3, deform=True)
    comm = mesh.comm
    W = create_mixed_space(mesh, "taylor-hood")
    p = create_particles(mesh, 10, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    w = smooth_function(W, 0)
    u, q = ufl.split(w)
    functional = m_p * (ufl.dot(u, u) * q + q**3) * dp
    residual = ufl.derivative(functional, w, ufl.TestFunction(W))
    jacobian = ufl.derivative(residual, w, ufl.TrialFunction(W))

    w0, w1 = smooth_function(W, 1), smooth_function(W, 2)
    w_p, w0_p, w1_p = (eval_at_particles(f, p) for f in (w, w0, w1))
    m = p.property("m").array[:, 0]

    def u_dot(f, g):
        return np.sum(f[:, :2] * g[:, :2], axis=1)

    q_p, q0, q1 = w_p[:, 2], w0_p[:, 2], w1_p[:, 2]
    assert dot(assemble_vector(leopart.forms.form(residual)), w0) \
        == pytest.approx(particle_sum(comm, m * (
            2 * u_dot(w_p, w0_p) * q_p
            + (u_dot(w_p, w_p) + 3 * q_p**2) * q0)), rel=1e-11)
    J = leopart.forms.form(jacobian)
    A = leopart.forms.assemble_matrix(leopart.forms.create_matrix(J), J)
    A.scatter_reverse()
    assert action(A, w0, w1) == pytest.approx(particle_sum(comm, m * (
        2 * u_dot(w0_p, w1_p) * q_p + 2 * u_dot(w_p, w0_p) * q1
        + 2 * u_dot(w_p, w1_p) * q0 + 6 * q_p * q0 * q1)), rel=1e-11)


def test_mixed_space_with_symmetric_tensor_space():
    mesh = create_mesh(CellType.triangle, np.float64, 3, deform=True)
    comm = mesh.comm
    cell = mesh.basix_cell()
    W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([
        basix.ufl.element("Lagrange", cell, 2),
        basix.ufl.element("Lagrange", cell, 1, shape=(2, 2), symmetry=True)]))
    p = create_particles(mesh, 8, {"t": (2, 2)})
    dp = leopart.forms.particle_measure(mesh, p)
    t_p = leopart.forms.ParticleCoefficient(mesh, p, "t")
    (r, s), (q, z) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
    a = leopart.forms.form(
        (r * q + ufl.inner(s, z) + r * ufl.inner(t_p, z)) * dp)
    A = leopart.forms.assemble_matrix(leopart.forms.create_matrix(a), a)
    A.scatter_reverse()

    def tensor(x, shift):
        return np.stack([x[0] + shift, x[0] * x[1], x[0] * x[1],
                         1 - x[1] + shift])
    w0, w1 = dolfinx.fem.Function(W), dolfinx.fem.Function(W)
    for w, shift in ((w0, 0), (w1, 1)):
        w.sub(0).interpolate(lambda x, shift=shift: x[0]**2 - x[1] + shift)
        w.sub(1).interpolate(lambda x, shift=shift: tensor(x, shift))
        w.x.scatter_forward()
    w0_p, w1_p = eval_at_particles(w0, p), eval_at_particles(w1, p)
    t = p.property("t").array.reshape(-1, 4)
    values = (w0_p[:, 0] * w1_p[:, 0]
              + np.sum(w0_p[:, 1:] * w1_p[:, 1:], axis=1)
              + w1_p[:, 0] * np.sum(t * w0_p[:, 1:], axis=1))
    assert action(A, w0, w1) == pytest.approx(
        particle_sum(comm, values), rel=1e-12)

    # As a coefficient, with every component of the tensor
    M = leopart.forms.form(ufl.inner(ufl.split(w0)[1], t_p) * dp)
    assert assemble_scalar(M) == pytest.approx(
        particle_sum(comm, t * w0_p[:, 1:]), rel=1e-12)


@pytest.mark.parametrize("family", ["RT", "N1curl"])
def test_rejects_vector_valued_basis(family):
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, (family, 1))
    p = create_particles(mesh, 3, {})
    dp = leopart.forms.particle_measure(mesh, p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = leopart.forms.form(ufl.inner(u, v) * dp)
    with pytest.raises(RuntimeError, match="scalar-valued basis"):
        leopart.forms.assemble_matrix(create_matrix(V, V), a)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.hexahedron])
def test_test_and_trial_spaces_of_different_bases(cell_type, dtype):
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    comm = mesh.comm
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p = create_particles(mesh, 12, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    w, r = smooth_function(V, 0), smooth_function(Q, 1)
    exact = particle_sum(comm, p.property("m").array[:, 0].astype(np.float64)
                         * eval_at_particles(w, p)[:, 0]
                         * eval_at_particles(r, p)[:, 0])

    # (test, trial) in (V, Q) and in (Q, V)
    for test, trial in ((w, r), (r, w)):
        a = leopart.forms.form(
            m_p * ufl.TrialFunction(trial.function_space)
            * ufl.TestFunction(test.function_space) * dp)
        A = leopart.forms.assemble_matrix(leopart.forms.create_matrix(a), a)
        A.scatter_reverse()
        assert action(A, test, trial) == pytest.approx(exact, rel=rtol(dtype))


@pytest.mark.parametrize("num_particles", [0, 1])
def test_layout_of_coefficient_arrays(num_particles):
    # An array of one row or of none has contiguous rows whatever its
    # strides, which NumPy leaves as those of the array it is a view of
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    x, c = leopart.generation.mesh_fill(mesh, 1, seed=1)
    n = min(x.shape[0], num_particles) if mesh.comm.rank == 0 else 0
    p = leopart.Particles(
        mesh.comm, np.c_[x, np.zeros_like(x[:, 0])][:n], c[:n])
    p.add_property("v", [3])
    dp = leopart.forms.particle_measure(mesh, p)
    v_p = leopart.forms.ParticleCoefficient(mesh, p, "v")
    M = leopart.forms.form(v_p[2] * dp)

    def cpp_form(array):
        return leopart.cpp.particle_form(
            [], M._mesh, p._cpp_object, M._integrand, [array])

    values = np.arange(3 * n, dtype=np.float64).reshape(3, n).T
    assert values.shape == (n, 3)
    form = dolfinx.fem.Form(cpp_form(values))
    coeffs = {(dolfinx.fem.IntegralType.cell, 0):
              leopart.cpp.cell_coefficients(M._mesh)}
    assert mesh.comm.allreduce(dolfinx.fem.assemble_scalar(
        form, np.zeros(0), coeffs)) == pytest.approx(
            mesh.comm.allreduce(np.sum(values[:, 2])))

    # Rows that are not contiguous
    if n > 0:
        with pytest.raises(TypeError, match="contiguous rows"):
            cpp_form(np.zeros((n, 6))[:, ::2])


def function_as_property(p, name, f, gradient=False):
    """A property of the particles that holds a function, or its gradient,
    evaluated before any form is assembled, as a coefficient"""
    shape = f.ufl_shape + ((f.function_space.mesh.geometry.dim,)
                           if gradient else ())
    if not p.property_exists(name):
        p.add_property(name, list(shape) or [1], f.x.array.dtype)
    evaluate = (leopart.transfer.evaluate_gradient_at_particles if gradient
                else leopart.transfer.evaluate_at_particles)
    p.property(name).array[:] = evaluate(p, f)
    return leopart.forms.ParticleCoefficient(f.function_space.mesh, p, name)


def assert_same_assembly(a, a_ref):
    """Compare the assembly of two forms, entry by entry"""
    def values(a):
        if a.rank == 0:
            return np.array([assemble_scalar(a)])
        return (assemble_vector(a).array if a.rank == 1
                else assemble_matrix(a).data)

    result, exact = values(a), values(a_ref)
    scale = MPI.COMM_WORLD.allreduce(np.abs(exact).max(initial=0),
                                     op=MPI.MAX)
    assert scale > 1e-3
    assert np.allclose(result, exact, rtol=0,
                       atol=rtol(exact.dtype) * scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_functions_evaluated_with_the_arguments(cell_type, dtype):
    # Functions of the space of the arguments, of another, and of one
    # whose basis is pushed forward, which the kernel evaluates,
    # against properties that hold their values
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    p = create_particles(mesh, 12, {"m": (1,)})
    dp = leopart.forms.particle_measure(mesh, p)
    m_p = leopart.forms.ParticleCoefficient(mesh, p, "m")
    family = {CellType.quadrilateral: "RTCF",
              CellType.hexahedron: "NCF"}.get(cell_type, "RT")
    V, Q, R = (dolfinx.fem.functionspace(mesh, element) for element in (
        ("Lagrange", 2), ("DG", 1), (family, 1)))
    f, g, r = (smooth_function(W, k) for k, W in enumerate((V, Q, R)))
    coefficients = (f, g, r, ufl.grad(f), ufl.grad(g))
    properties = (function_as_property(p, "f", f),
                  function_as_property(p, "g", g),
                  function_as_property(p, "r", r),
                  function_as_property(p, "grad_f", f, True),
                  function_as_property(p, "grad_g", g, True))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    for make_form in (
            lambda f, g, r, df, dg: m_p * (f * g + ufl.dot(r, r)) * dp,
            lambda f, g, r, df, dg: ufl.dot(r, df) * dp,
            lambda f, g, r, df, dg: m_p * f * v * dp,
            lambda f, g, r, df, dg: g * ufl.dot(r, ufl.grad(v)) * dp,
            lambda f, g, r, df, dg: (f + ufl.dot(df, dg)) * v * dp,
            lambda f, g, r, df, dg: ufl.inner(df, ufl.grad(v)) * dp,
            lambda f, g, r, df, dg: (2 + f * g) * u * v * dp,
            lambda f, g, r, df, dg: (
                ufl.dot(r, ufl.grad(u)) * v + ufl.dot(df, dg) * u * v) * dp):
        assert_same_assembly(leopart.forms.form(make_form(*coefficients)),
                             leopart.forms.form(make_form(*properties)))


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.quadrilateral])
def test_functions_in_batches_of_cells(cell_type):
    # A cell with more particles than a batch holds, cells without any,
    # and the forms assembled again once the function has changed and
    # the particles have moved
    mesh = create_mesh(cell_type, np.float64, 4, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    f = smooth_function(V, 0)
    x, c = leopart.generation.mesh_fill(mesh, 700, seed=1)
    keep = (c % 3 == 0) & (np.arange(len(c)) % (1 + 50 * (c % 2)) == 0)
    p = leopart.Particles(mesh.comm, np.c_[x, np.zeros(len(c))][keep],
                          c[keep])
    dp = leopart.forms.particle_measure(mesh, p)
    v, df = ufl.TestFunction(V), ufl.grad(f)
    f_p = function_as_property(p, "f", f)
    df_p = function_as_property(p, "grad_f", f, True)
    forms = [(leopart.forms.form(a), leopart.forms.form(a_ref))
             for a, a_ref in (
                 (f * ufl.dot(df, df) * dp, f_p * ufl.dot(df_p, df_p) * dp),
                 ((f + f.dx(0)) * v * dp, (f_p + df_p[0]) * v * dp))]
    for form, reference in forms:
        assert_same_assembly(form, reference)

    f.x.array[:] = 1 + f.x.array**2
    centroids = dolfinx.mesh.compute_midpoints(
        mesh, mesh.topology.dim, p.particle_to_cell())
    p.x().array[:] += 0.25 * (centroids - p.x().array)
    function_as_property(p, "f", f)
    function_as_property(p, "grad_f", f, True)
    for form, reference in forms:
        assert_same_assembly(form, reference)


def test_lifting_with_functions():
    # Lifting calls the kernel for the cells with a boundary condition
    # only
    mesh = create_mesh(CellType.quadrilateral, np.float64, 6, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(mesh, 8, {})
    dp = leopart.forms.particle_measure(mesh, p)
    f = smooth_function(V, 0)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = V.tabulate_dof_coordinates()
    dofs = np.flatnonzero((x[:, 0] < 0.1) | (x[:, 1] > 0.9)).astype(np.int32)
    bc = dolfinx.fem.dirichletbc(smooth_function(V, 1), dofs)

    def lift(f, df):
        a = leopart.forms.form((f + df[1]) * u * v * dp)
        b = dolfinx.fem.create_vector(V, np.float64)
        b.array[:] = 0
        leopart.forms.apply_lifting(b.array, a, [bc])
        b.scatter_reverse(dolfinx.la.InsertMode.add)
        return b.array

    exact = lift(function_as_property(p, "f", f),
                 function_as_property(p, "grad_f", f, True))
    assert mesh.comm.allreduce(np.abs(exact).max(), op=MPI.MAX) > 0.01
    assert np.allclose(lift(f, ufl.grad(f)), exact, rtol=0, atol=1e-12)


def test_function_on_another_mesh():
    mesh, other = (create_mesh(CellType.triangle, np.float64, 2)
                   for _ in range(2))
    p = create_particles(mesh, 3, {})
    f = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 1)))
    g = dolfinx.fem.Function(dolfinx.fem.functionspace(other, ("DG", 1)))
    M = leopart.forms.form(f * leopart.forms.particle_measure(mesh, p))
    with pytest.raises(RuntimeError, match="the form's mesh"):
        leopart.cpp.particle_form([], M._mesh, p._cpp_object, M._integrand,
                                  [(g._cpp_object, False)])


def test_rejects_property_of_another_dtype():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p = create_particles(mesh, 3, {})
    p.add_property("s", [1], np.float32)
    dp = leopart.forms.particle_measure(mesh, p)
    s_p = leopart.forms.ParticleCoefficient(mesh, p, "s")
    L = leopart.forms.form(s_p * ufl.TestFunction(V) * dp)
    b = dolfinx.fem.create_vector(V, np.float64)
    with pytest.raises(RuntimeError):
        leopart.forms.assemble_vector(b.array, L)


def assemble_with_reference(a_p, a_dx):
    """The matrices, vectors or values of a form of sums over particles
    and of a form of integrals over cells, as arrays of the same
    layout"""
    a = leopart.forms.form(a_p)
    reference = dolfinx.fem.form(a_dx, dtype=a.dtype)
    if a.rank == 0:
        comm = reference.mesh.comm
        return (np.array([comm.allreduce(value, op=MPI.SUM)], dtype=a.dtype)
                for value in (leopart.forms.assemble_scalar(a),
                              dolfinx.fem.assemble_scalar(reference)))
    if a.rank == 2 and len({V.dofmap.index_map_bs
                            for V in a.function_spaces}) == 2:
        # In PETSc matrices: DOLFINx's MatrixCSR has one block size
        from dolfinx.fem import petsc
        A = leopart.forms.create_matrix_petsc(a)
        A_ref = leopart.forms.create_matrix_petsc(a)
        leopart.forms.assemble_matrix(A, a)
        petsc.assemble_matrix(A_ref, reference)
        values = []
        for matrix in (A, A_ref):
            matrix.assemble()
            values.append(matrix.getValuesCSR()[2].copy())
            matrix.destroy()
        return values
    if a.rank == 1:
        b, b_ref = (dolfinx.fem.create_vector(a.function_spaces[0], a.dtype)
                    for _ in range(2))
        b.array[:] = 0
        b_ref.array[:] = 0
        leopart.forms.assemble_vector(b.array, a)
        dolfinx.fem.assemble_vector(b_ref.array, reference)
        for vector in (b, b_ref):
            vector.scatter_reverse(dolfinx.la.InsertMode.add)
        return b.array, b_ref.array
    A, A_ref = leopart.forms.create_matrix(a), leopart.forms.create_matrix(a)
    leopart.forms.assemble_matrix(A, a)
    dolfinx.fem.assemble_matrix(A_ref, reference)
    for matrix in (A, A_ref):
        matrix.scatter_reverse()
    return A.data, A_ref.data


def assert_forms_match(make_form, mesh, p, degree):
    """Compare a form of sums over the particles of
    quadrature_particles with the form of integrals by DOLFINx with the
    same rule, entry by entry. make_form gives either form from the
    weight and the measure to multiply its integrand by."""
    dp = leopart.forms.particle_measure(mesh, p)
    w_p = leopart.forms.ParticleCoefficient(mesh, p, "w")
    dx = ufl.dx(domain=mesh, metadata={"quadrature_degree": degree})
    values, exact = assemble_with_reference(make_form(w_p, dp),
                                            make_form(1.0, dx))
    scale = mesh.comm.allreduce(np.abs(exact).max(initial=0), op=MPI.MAX)
    assert scale > 1e-3
    assert np.allclose(values, exact, rtol=0, atol=rtol(values.dtype) * scale)


def assert_matches_cell_integrals(integrand, mesh, p, degree):
    """Compare the sum over the particles of quadrature_particles of an
    integrand times the weights with the integrand's integral by
    DOLFINx with the same rule, entry by entry"""
    assert_forms_match(lambda w, dm: integrand * w * dm, mesh, p, degree)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
@pytest.mark.parametrize("element", [("Lagrange", 2), ("DG", 1, "vector")])
def test_gradients_of_arguments(element, cell_type, dtype):
    # The stiffness matrix, a gradient of the trial function alone and
    # one of the test function alone. Deformed, the quadrilaterals and
    # hexahedra have a Jacobian for each particle.
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    gdim = mesh.geometry.dim
    family, degree, *shape = element
    V = dolfinx.fem.functionspace(
        mesh, (family, degree, *([(gdim,)] if shape else [])))
    p, _X = quadrature_particles(mesh, 4)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    e = dolfinx.fem.Constant(mesh, np.arange(1, gdim + 1, dtype=dtype))
    g = smooth_function(V, 1)
    x = ufl.SpatialCoordinate(mesh)
    for integrand in (
            ufl.inner(ufl.grad(u), ufl.grad(v)),
            ufl.inner(ufl.dot(ufl.grad(u), e), v) * (1 + x[0]),
            ufl.inner(g, ufl.dot(ufl.grad(v), e)) + ufl.inner(g, v)):
        assert_matches_cell_integrals(integrand, mesh, p, 4)


@pytest.mark.parametrize(("cell_type", "dtype"), [
    (CellType.triangle, np.float64), (CellType.hexahedron, np.float32)])
def test_gradients_of_arguments_of_mixed_space(cell_type, dtype):
    mesh = create_mesh(cell_type, dtype, 2, deform=True)
    W = create_mixed_space(mesh, "taylor-hood")
    p, _X = quadrature_particles(mesh, 4)
    (u, r), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
    assert_matches_cell_integrals(
        ufl.inner(ufl.sym(ufl.grad(u)), ufl.grad(v)) - r * ufl.div(v)
        + q * ufl.div(u) + r * q, mesh, p, 4)
    assert_matches_cell_integrals(
        ufl.inner(ufl.grad(r), v) + r.dx(0) * q, mesh, p, 4)
    f = smooth_function(dolfinx.fem.functionspace(mesh, ("DG", 1)), 0)
    assert_matches_cell_integrals(
        f * ufl.div(v) + ufl.inner(ufl.grad(q), ufl.as_vector(
            [f] * mesh.geometry.dim)), mesh, p, 4)


def test_gradients_of_arguments_of_different_spaces():
    # Spaces of different bases and blocks, the gradient of one of them
    # only, and a space of symmetric tensors
    pytest.importorskip("petsc4py")
    from petsc4py import PETSc
    if PETSc.ScalarType != np.float64:
        pytest.skip("PETSc scalar type is not float64")

    mesh = create_mesh(CellType.triangle, np.float64, 3, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
    Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    S = dolfinx.fem.functionspace(mesh, basix.ufl.element(
        "Lagrange", mesh.basix_cell(), 1, shape=(2, 2), symmetry=True))
    p, _X = quadrature_particles(mesh, 4)
    assert_matches_cell_integrals(
        ufl.TestFunction(Q) * ufl.div(ufl.TrialFunction(V)), mesh, p, 4)
    assert_matches_cell_integrals(
        ufl.inner(ufl.TestFunction(V), ufl.grad(ufl.TrialFunction(Q))),
        mesh, p, 4)
    tau, v = ufl.TrialFunction(S), ufl.TestFunction(V)
    assert_matches_cell_integrals(
        ufl.inner(ufl.div(tau), v) + ufl.inner(tau, ufl.grad(v)), mesh, p, 4)
    assert_matches_cell_integrals(
        ufl.inner(ufl.div(ufl.TestFunction(S)), smooth_function(V, 0)),
        mesh, p, 4)


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.quadrilateral])
def test_gradients_of_arguments_on_curved_cells(cell_type):
    mesh = create_mesh(cell_type, np.float64, 2, deform=True, degree=2)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    p, _X = quadrature_particles(mesh, 6)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    assert_matches_cell_integrals(
        ufl.inner(ufl.grad(u), ufl.grad(v)), mesh, p, 6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_gradients_of_functions(cell_type, dtype):
    # In a functional, a linear and a bilinear form, with the gradients
    # of the arguments and without
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    gdim = mesh.geometry.dim
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,)))
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p, _X = quadrature_particles(mesh, 4)
    f, g = smooth_function(V, 0), smooth_function(Q, 1)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    for integrand in (
            ufl.inner(ufl.grad(f), ufl.grad(f)) + ufl.div(f) * g
            + ufl.dot(ufl.grad(g), f),
            ufl.inner(ufl.grad(f), ufl.grad(v)) + ufl.inner(
                ufl.dot(ufl.grad(f), f), v) + ufl.dot(ufl.grad(g), v),
            ufl.inner(ufl.dot(ufl.grad(f), u), v) + ufl.inner(
                ufl.dot(ufl.grad(u), f), v) + g.dx(0) * ufl.inner(u, v)):
        assert_matches_cell_integrals(integrand, mesh, p, 4)

    # The gradient is evaluated at each assembly
    M = leopart.forms.form(
        ufl.div(f) * leopart.forms.particle_measure(mesh, p))
    value = assemble_scalar(M)
    f.x.array[:] *= 2
    assert assemble_scalar(M) == pytest.approx(2 * value, rel=rtol(dtype))


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.hexahedron])
def test_derivatives_of_a_functional_of_gradients(cell_type):
    # The stiffness matrix and its action, as the derivatives of an
    # energy
    mesh = create_mesh(cell_type, np.float64, 3, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
    p, _X = quadrature_particles(mesh, 4)
    f = smooth_function(V, 0)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    def energy(w, dm):
        return (0.5 + f**2) * ufl.inner(ufl.grad(f), ufl.grad(f)) * w * dm

    def residual(w, dm):
        return ufl.derivative(energy(w, dm), f, v)

    assert_forms_match(residual, mesh, p, 4)
    assert_forms_match(
        lambda w, dm: ufl.derivative(residual(w, dm), f, u), mesh, p, 4)


@pytest.mark.parametrize("kind", ["taylor-hood", "nested"])
def test_gradients_of_function_of_mixed_space(kind):
    mesh = create_mesh(CellType.quadrilateral, np.float64, 3, deform=True)
    W = create_mixed_space(mesh, kind)
    p, _X = quadrature_particles(mesh, 4)
    w = smooth_function(W, 0)
    e = ufl.as_vector(np.arange(1.0, 1 + W.value_size))
    assert_matches_cell_integrals(
        ufl.inner(ufl.grad(w), ufl.grad(w)) + ufl.dot(e, w.dx(1)),
        mesh, p, 4)

    # The gradients of its parts from ufl.split
    part = ufl.split(w)[1]
    assert_matches_cell_integrals(
        ufl.inner(ufl.grad(part), ufl.grad(part)) + ufl.dot(
            ufl.as_vector([1.0, 2.0]), ufl.grad(w[0])) * w[2], mesh, p, 4)


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.tetrahedron])
@pytest.mark.parametrize("family", ["RT", "N1curl"])
def test_gradients_of_function_of_mapped_basis(family, cell_type):
    # Moving the vertices of simplices leaves them affine
    mesh = create_mesh(cell_type, np.float64, 3, deform=True)
    V = dolfinx.fem.functionspace(mesh, (family, 2))
    Q = dolfinx.fem.functionspace(mesh, ("DG", 1))
    p, _X = quadrature_particles(mesh, 4)
    f = smooth_function(V, 0)
    assert_matches_cell_integrals(
        ufl.div(f)**2 + ufl.inner(ufl.grad(f), ufl.grad(f)), mesh, p, 4)
    assert_matches_cell_integrals(
        (ufl.div(f) + ufl.inner(ufl.curl(f), ufl.curl(f)))
        * ufl.TestFunction(Q), mesh, p, 4)


def test_gradient_of_function_of_mapped_basis_needs_affine_cells():
    mesh = create_mesh(CellType.quadrilateral, np.float64, 2)
    V = dolfinx.fem.functionspace(mesh, ("RTCF", 1))
    p = create_particles(mesh, 3, {})
    M = leopart.forms.form(ufl.div(dolfinx.fem.Function(V))
                           * leopart.forms.particle_measure(mesh, p))
    with pytest.raises(RuntimeError, match="affine cells"):
        leopart.forms.assemble_scalar(M)
