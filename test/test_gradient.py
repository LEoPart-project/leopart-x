# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from helpers.common import create_mesh, smooth_function
from helpers.quadrature import (
    evaluate_at_quadrature_particles,
    quadrature_particles,
)

import basix.ufl
import dolfinx
import leopart
import ufl

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]


def assert_gradient(f, p, X, expression=None):
    """Compare the gradient of f at the particles with DOLFINx's at the
    quadrature points that the particles are at"""
    mesh = f.function_space.mesh
    dtype = mesh.geometry.x.dtype
    exact = evaluate_at_quadrature_particles(
        ufl.grad(f if expression is None else expression), mesh, X)
    gradient = leopart.transfer.evaluate_gradient_at_particles(p, f)
    assert gradient.dtype == dtype
    assert gradient.shape == exact.shape
    scale = mesh.comm.allreduce(np.abs(exact).max(initial=0), op=MPI.MAX)
    assert scale > 0.1
    assert np.allclose(gradient, exact, rtol=0,
                       atol=2000 * np.finfo(dtype).eps * scale)
    return gradient


@pytest.mark.parametrize("deform", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", cell_types)
@pytest.mark.parametrize("element", [
    ("Lagrange", 1), ("Lagrange", 2), ("DG", 2), ("Lagrange", 2, "vector"),
    ("DG", 1, (3,)), ("Lagrange", 1, "symmetric")])
def test_gradient_of_scalar_basis(element, cell_type, dtype, deform):
    mesh = create_mesh(cell_type, dtype, 3, deform)
    gdim = mesh.geometry.dim
    family, degree, *shape = element
    if shape == ["symmetric"]:
        V = dolfinx.fem.functionspace(mesh, basix.ufl.element(
            family, mesh.basix_cell(), degree, shape=(gdim, gdim),
            symmetry=True, dtype=dtype))
    else:
        V = dolfinx.fem.functionspace(
            mesh, (family, degree,
                   *([(gdim,)] if shape == ["vector"] else shape)))
    p, X = quadrature_particles(mesh, 3)
    f = smooth_function(V, 0)
    gradient = assert_gradient(f, p, X)

    if shape == ["symmetric"]:
        gradient = gradient.reshape(-1, gdim, gdim, gdim)
        assert np.array_equal(gradient, gradient.transpose(0, 2, 1, 3))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.tetrahedron])
@pytest.mark.parametrize("element", [("RT", 1), ("RT", 2), ("N1curl", 1),
                                     ("N1curl", 2), ("BDM", 1)])
def test_gradient_of_mapped_basis_on_affine_cells(element, cell_type, dtype):
    # Moving the vertices of simplices leaves them affine
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    V = dolfinx.fem.functionspace(mesh, element)
    p, X = quadrature_particles(mesh, 3)
    f = smooth_function(V, 0)
    gradient = assert_gradient(f, p, X)

    # The divergence, which the degrees of freedom of RT and BDM control
    gdim = mesh.geometry.dim
    div = evaluate_at_quadrature_particles(ufl.div(f), mesh, X)[:, 0]
    scale = mesh.comm.allreduce(np.abs(div).max(initial=0), op=MPI.MAX)
    assert np.allclose(
        np.trace(gradient.reshape(-1, gdim, gdim), axis1=1, axis2=2), div,
        rtol=0, atol=2000 * np.finfo(dtype).eps * max(scale, 1))


@pytest.mark.parametrize("cell_type", [CellType.triangle,
                                       CellType.hexahedron])
def test_gradient_of_subfunctions(cell_type):
    # The parts of a function of a mixed space, in place in its DoFs
    mesh = create_mesh(cell_type, np.float64, 3, deform=True)
    gdim = mesh.geometry.dim
    cell = mesh.basix_cell()
    W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([
        basix.ufl.element("Lagrange", cell, 2, shape=(gdim,)),
        basix.ufl.element("Lagrange", cell, 1)]))
    w = smooth_function(W, 0)
    p, X = quadrature_particles(mesh, 3)
    for i, part in enumerate(ufl.split(w)):
        assert_gradient(w.sub(i), p, X, part)

    p.add_property("grad", [gdim + 1, gdim])
    with pytest.raises(RuntimeError, match="mixed"):
        leopart.transfer.transfer_gradient_to_particles(
            p, p.property("grad"), w)


def test_transfer_gradient_to_particles():
    mesh = create_mesh(CellType.quadrilateral, np.float64, 3, deform=True)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
    f = smooth_function(V, 0)
    p, _X = quadrature_particles(mesh, 3)
    p.add_property("grad", [2, 2])
    p.property("grad").array[:] = -1
    leopart.transfer.transfer_gradient_to_particles(
        p, p.property("grad"), f)
    assert np.array_equal(
        p.property("grad").array.reshape(-1, 4),
        leopart.transfer.evaluate_gradient_at_particles(p, f))

    # The property holds the gradient and nothing else
    p.add_property("wide", [5])
    with pytest.raises(RuntimeError, match="value size"):
        leopart.transfer.transfer_gradient_to_particles(
            p, p.property("wide"), f)


@pytest.mark.parametrize("family", ["RTCF", "RTCE"])
def test_gradient_of_mapped_basis_needs_affine_cells(family):
    mesh = create_mesh(CellType.quadrilateral, np.float64, 3, deform=True)
    V = dolfinx.fem.functionspace(mesh, (family, 1))
    p, _X = quadrature_particles(mesh, 3)
    with pytest.raises(RuntimeError, match="affine"):
        leopart.transfer.evaluate_gradient_at_particles(
            p, dolfinx.fem.Function(V))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("cell_type", "element"), [
    (CellType.triangle, ("Lagrange", 2)),
    (CellType.hexahedron, ("Lagrange", 2, (3,))),
    (CellType.quadrilateral, ("DG", 1, "symmetric")),
    (CellType.triangle, ("RT", 2)),
    (CellType.tetrahedron, ("N1curl", 1))])
def test_value_and_gradient_in_one_pass(element, cell_type, dtype):
    # The same as each on its own, to the bit
    mesh = create_mesh(cell_type, dtype, 3, deform=True)
    gdim = mesh.geometry.dim
    family, degree, *shape = element
    if shape == ["symmetric"]:
        V = dolfinx.fem.functionspace(mesh, basix.ufl.element(
            family, mesh.basix_cell(), degree, shape=(gdim, gdim),
            symmetry=True, dtype=dtype))
    else:
        V = dolfinx.fem.functionspace(mesh, (family, degree, *shape))
    p, _X = quadrature_particles(mesh, 3)
    f = smooth_function(V, 0)
    value, gradient = leopart.transfer.evaluate_value_and_gradient_at_particles(
        p, f)
    assert value.dtype == dtype
    assert gradient.dtype == dtype
    assert np.array_equal(
        value, leopart.transfer.evaluate_at_particles(p, f))
    assert np.array_equal(
        gradient, leopart.transfer.evaluate_gradient_at_particles(p, f))
