# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart.cpp as pyleopart
import leopart.forms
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


def create_particles(mesh, np_per_cell, fields):
    """Particles filling a mesh, with fields of the given value shapes
    and of the dtype of the mesh's geometry, holding random values"""
    x, c = pyleopart.mesh_fill(mesh._cpp_object, np_per_cell, seed=1)
    if mesh.geometry.dim == 2:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    p = pyleopart.Particles(mesh.comm, x, c)
    rng = np.random.default_rng(7 + mesh.comm.rank)
    for name, shape in fields.items():
        p.add_field(name, list(shape))
        data = p.field(name).data()
        data[:] = rng.random(data.shape)
    return p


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


def test_unknown_field():
    mesh = create_mesh(CellType.triangle, np.float64, 2)
    p = create_particles(mesh, 3, {})
    with pytest.raises(IndexError):
        leopart.forms.ParticleCoefficient(mesh, p, "missing")
