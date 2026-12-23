# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from helpers.common import create_mesh, smooth_function

import dolfinx
import leopart
import ufl

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]


def create_particles(mesh, np_per_cell, properties):
    """Particles filling a mesh, with three position components and
    properties of the given value shapes that hold random values"""
    x, c = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
    x3 = np.zeros((x.shape[0], 3), dtype=x.dtype)
    x3[:, :x.shape[1]] = x
    p = leopart.Particles(mesh.comm, x3, c)
    rng = np.random.default_rng(7 + mesh.comm.rank)
    for name, shape in properties.items():
        p.add_property(name, list(shape))
        data = p.property(name).array
        data[:] = rng.random(data.shape) - 0.5
    return p


def coefficients(mesh, p, *names):
    return [leopart.forms.ParticleCoefficient(mesh, p, name)
            for name in names]


def evaluate(e, p):
    """The expression at the particles, in a new property"""
    compiled = leopart.forms.expression(e, p)
    assert compiled.ufl_shape == e.ufl_shape
    name = f"result {e.ufl_shape}"
    p.add_property(name, list(e.ufl_shape) or [1], compiled.dtype)
    prop = p.property(name)
    prop.array[:] = np.nan
    prop.interpolate(compiled)
    return prop.array


def assert_close(values, exact):
    exact = np.asarray(exact).reshape(values.shape)
    scale = MPI.COMM_WORLD.allreduce(np.abs(exact).max(initial=0),
                                     op=MPI.MAX)
    assert scale > 1e-3
    assert np.allclose(values, exact, rtol=0,
                       atol=2000 * np.finfo(values.dtype).eps * scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
def test_properties_functions_and_gradients(cell_type, dtype):
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    gdim = mesh.geometry.dim
    p = create_particles(mesh, 12, {"s": (1,), "t": (gdim, gdim)})
    s, t = coefficients(mesh, p, "s", "t")
    u = smooth_function(
        dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,))), 0)
    q = smooth_function(dolfinx.fem.functionspace(mesh, ("DG", 1)), 1)
    k = dolfinx.fem.Constant(mesh, dtype(0.75))
    x = ufl.SpatialCoordinate(mesh)

    s_p = p.property("s").array[:, 0]
    t_p = p.property("t").array.reshape(-1, gdim, gdim)
    x_p = p.x().array[:, :gdim]
    u_p = leopart.transfer.evaluate_at_particles(p, u)
    q_p = leopart.transfer.evaluate_at_particles(p, q)[:, 0]
    du_p = leopart.transfer.evaluate_gradient_at_particles(
        p, u).reshape(-1, gdim, gdim)

    # A scalar, a vector and a tensor that is not symmetric, the
    # components of which are in the property's order
    assert_close(evaluate(k * s * q + ufl.div(u), p),
                 0.75 * s_p * q_p + np.trace(du_p, axis1=1, axis2=2))
    assert_close(evaluate(ufl.dot(t, u) + s * x, p),
                 np.einsum("pij,pj->pi", t_p, u_p) + s_p[:, None] * x_p)
    assert_close(evaluate(t + k * ufl.dot(ufl.grad(u), t), p),
                 t_p + 0.75 * np.einsum("pij,pjk->pik", du_p, t_p))


def test_expressions_without_functions():
    # Branches, a component that is zero, and the derivative of an
    # energy with respect to a property
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    p = create_particles(mesh, 12, {"s": (1,), "t": (2, 2)})
    s, t = coefficients(mesh, p, "s", "t")
    s_p, t_p = p.property("s").array[:, 0], p.property("t").array
    assert_close(evaluate(ufl.conditional(ufl.gt(s, 0.1), s, -2 * s), p),
                 np.where(s_p > 0.1, s_p, -2 * s_p))
    assert_close(evaluate(ufl.as_vector([0, s]), p),
                 np.c_[np.zeros_like(s_p), s_p])
    f = ufl.variable(t)
    assert_close(evaluate(ufl.diff(ufl.inner(f, f) / 2, f), p), t_p)


def test_constitutive_law():
    # The stress of a neo-Hookean energy, by differentiation
    mesh = create_mesh(CellType.quadrilateral, np.float64, 3, deform=True)
    p = create_particles(mesh, 12, {})
    u = smooth_function(
        dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,))), 0)
    u.x.array[:] *= 0.05
    F = ufl.variable(ufl.Identity(2) + ufl.grad(u))
    J = ufl.det(F)
    energy = (ufl.tr(F.T * F) - 2 - 2 * ufl.ln(J)) / 2 + 3 * (J - 1)**2 / 2
    F_p = np.eye(2) + leopart.transfer.evaluate_gradient_at_particles(
        p, u).reshape(-1, 2, 2)
    J_p = np.linalg.det(F_p)[:, None, None]
    F_inv_t = np.linalg.inv(F_p).transpose(0, 2, 1)
    assert_close(evaluate(ufl.diff(energy, F), p),
                 F_p - F_inv_t + 3 * (J_p - 1) * J_p * F_inv_t)


@pytest.mark.parametrize("cell_type", cell_types)
def test_matches_accumulate_to_particles(cell_type):
    mesh = create_mesh(cell_type, np.float64, 3, deform=True)
    p = create_particles(mesh, 12, {"s": (1,), "r": (1,)})
    p.property("r").array[:] = p.property("s").array
    s, = coefficients(mesh, p, "s")
    f = smooth_function(dolfinx.fem.functionspace(mesh, ("Lagrange", 2)), 0)
    leopart.transfer.accumulate_to_particles(p, p.property("r"), 0.5, 2.0, f)
    p.property("s").interpolate(
        leopart.forms.expression(0.5 * s + 2.0 * f, p))
    assert_close(p.property("s").array, p.property("r").array)


@pytest.mark.parametrize("cell_type", [CellType.tetrahedron,
                                       CellType.hexahedron])
def test_evaluates_into_the_positions(cell_type):
    # A function of the positions that are written, in many batches of
    # cells
    mesh = create_mesh(cell_type, np.float64, 4, deform=True)
    p = create_particles(mesh, 30, {})
    u = smooth_function(
        dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,))), 0)
    x = ufl.SpatialCoordinate(mesh)
    exact = (p.x().array + 0.1 * x_swapped(p.x().array)
             * leopart.transfer.evaluate_at_particles(p, u))
    p.x().interpolate(leopart.forms.expression(
        x + 0.1 * ufl.as_vector([x[1] * u[0], x[0] * u[1], x[2] * u[2]]),
        p))
    assert_close(p.x().array, exact)


def x_swapped(x):
    return x[:, [1, 0, 2]].copy()


def test_is_read_at_each_evaluation():
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    p = create_particles(mesh, 40, {"s": (1,), "r": (1,)})
    s, = coefficients(mesh, p, "s")
    f = smooth_function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)), 0)
    k = dolfinx.fem.Constant(mesh, 2.0)
    e = leopart.forms.expression(k * s * f, p)

    def check():
        p.property("r").interpolate(e)
        assert_close(p.property("r").array, float(k.value)
                     * p.property("s").array
                     * leopart.transfer.evaluate_at_particles(p, f))

    check()
    k.value = 3.0
    f.x.array[:] += 1.0
    p.property("s").array[:] += 1.0
    check()
    # Fewer particles, and cells without any
    cells = p.particle_to_cell()
    p.delete_particles(np.flatnonzero(
        (cells % 3 == 0) | (np.arange(len(cells)) % 2 == 0)).astype(np.int32))
    check()


def test_rejected_expressions():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    p = create_particles(mesh, 3, {"s": (1,), "v": (3,), "w": (2,)})
    other = create_particles(mesh, 3, {"s": (1,)})
    s, = coefficients(mesh, p, "s")
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    f = dolfinx.fem.Function(V)
    expression = leopart.forms.expression
    with pytest.raises(ValueError, match="test or trial functions"):
        expression(s * ufl.TestFunction(V), p)
    with pytest.raises(ValueError, match="is zero"):
        expression(0 * s, p)
    with pytest.raises(ValueError, match="is zero"):
        expression(ufl.grad(ufl.grad(ufl.SpatialCoordinate(mesh))), p)
    with pytest.raises(ValueError, match="of a mesh"):
        expression(ufl.as_vector([1.0, 2.0]), p)
    with pytest.raises(ValueError, match="second derivatives"):
        expression(ufl.div(ufl.grad(f)), p)
    with pytest.raises(TypeError, match="of its particles"):
        expression(s, other)

    # A vector on a mesh in two dimensions and a property of three
    # components
    with pytest.raises(RuntimeError, match="value size 3"):
        p.property("v").interpolate(expression(ufl.grad(f), p))
    p.property("w").interpolate(expression(ufl.grad(f), p))
    # Properties of fewer and of more particles than the expression's
    for np_per_cell in (2, 4):
        q = create_particles(mesh, np_per_cell, {"s": (1,)})
        values = q.property("s").array.copy()
        with pytest.raises(RuntimeError, match="values, and the expression"):
            q.property("s").interpolate(expression(2 * s, p))
        assert np.array_equal(q.property("s").array, values)
    p.add_property("s32", [1], np.float32)
    with pytest.raises(TypeError):
        p.property("s32").interpolate(expression(s, p))
