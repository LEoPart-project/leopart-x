# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Sums over particles written in UFL.

With `dp = particle_measure(mesh, particles)`, the integral of an
expression against `dp` is the sum of the expression over the particles,

    f * dp = sum_p f(x_p),

for particles at x_p. Test and trial functions and functions of the mesh
are evaluated at the particles, and a `ParticleCoefficient` is a field
of the particles, which has a value at each particle and nowhere else.
So the mass matrix of the particles on a space, weighted by a particle
field, and the load vector of another field are

    m_p = ParticleCoefficient(mesh, particles, "mass")
    phi_p = ParticleCoefficient(mesh, particles, "phi")
    a = m_p * u * v * dp
    L = m_p * phi_p * v * dp
"""

import basix.ufl
import ufl


def particle_measure(mesh, particles):
    """The measure of a sum over particles.

    Args:
        mesh: The mesh that the particles are in.
        particles: The particles.

    Returns:
        A UFL measure of the `custom` integral type, with the particles
        as its subdomain data.
    """
    return ufl.Measure("dc", domain=mesh, subdomain_data=particles)


class ParticleCoefficient(ufl.Coefficient):
    """A field of particles as a coefficient of a form.

    It has a value at each particle only, so it belongs in integrals
    against a `particle_measure` of the same particles, and it has no
    derivatives.

    The field is looked up by its name when a form is assembled, and
    read as it is then.
    """

    def __init__(self, mesh, particles, name):
        """
        Args:
            mesh: The mesh that the particles are in.
            particles: The particles.
            name: The name of the field. A field of one component is a
                scalar, and any other has the field's value shape.
        """
        field = particles.field(name)
        shape = tuple(field.value_shape)
        element = basix.ufl.element(
            "DG", mesh.basix_cell(), 0,
            shape=None if field.value_size == 1 and len(shape) < 2 else shape,
            dtype=mesh.geometry.x.dtype)
        super().__init__(ufl.FunctionSpace(mesh.ufl_domain(), element))
        self.particles = particles
        self.name = name
