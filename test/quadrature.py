# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Particles at the points of a quadrature rule, with which a sum over
particles is an integral that DOLFINx computes too."""

import numpy as np

import basix
import dolfinx
import leopart.cpp as pyleopart
import ufl


def quadrature_particles(mesh, degree):
    """Particles at the points of the quadrature rule of a degree in
    each owned cell, cell by cell, in the order of the rule's points.

    Returns the particles, with a field "w" of the rule's weights times
    the Jacobian's determinant, so that the sum over the particles of w
    times an integrand is the integrand's integral by the rule, and the
    rule's points on the reference cell.
    """
    dtype = mesh.geometry.x.dtype
    X, weights = basix.make_quadrature(mesh.basix_cell(), degree)
    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cells = np.arange(num_cells, dtype=np.int32)

    def at_points(expression):
        return dolfinx.fem.Expression(
            expression, X.astype(dtype), dtype=dtype).eval(
                mesh, cells).reshape(num_cells * X.shape[0], -1)

    x = np.zeros((num_cells * X.shape[0], 3), dtype=dtype)
    x[:, :mesh.geometry.dim] = at_points(ufl.SpatialCoordinate(mesh))
    particle_cells = np.repeat(cells, X.shape[0])
    p = pyleopart.Particles(mesh.comm, x, particle_cells)
    assert np.array_equal(p.particle_to_cell(), particle_cells)
    assert np.array_equal(p.x().data(), x)

    p.add_field("w", [1])
    detJ = at_points(ufl.JacobianDeterminant(mesh))
    p.field("w").data()[:] = np.abs(detJ) * np.tile(
        weights, num_cells)[:, None]
    return p, X


def evaluate_at_quadrature_particles(expression, mesh, X):
    """A UFL expression at the particles of quadrature_particles,
    evaluated by DOLFINx at the rule's points X, shape (number of
    particles, value size)"""
    dtype = mesh.geometry.x.dtype
    num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    return dolfinx.fem.Expression(
        expression, X.astype(dtype), dtype=dtype).eval(
            mesh, np.arange(num_cells, dtype=np.int32)).reshape(
                num_cells * X.shape[0], -1)
