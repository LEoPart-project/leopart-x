# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Particles that act over the piece of material they stand for."""

from __future__ import annotations

import typing

import leopart.cpp as _cpp
from leopart.particles import Particles

if typing.TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from leopart.particles import Property


class ParticleDomains:
    """The domains of particles: the piece of material that each particle
    stands for, a parallelogram or parallelepiped centred on it, with
    points spread over it.

    Where a material stretches, its particles move apart, until a sum
    over them no longer approximates an integral over the material. The
    points of their domains spread out with the material instead.

    The points are themselves particles, `points`, and are used as any
    others are. For particles with a deformation gradient `F` and the
    edges of their undeformed domains `initial_edges`, a force that acts
    over the domains is assembled by

        domains.place(F.array @ initial_edges.array)
        parent = domains.points.property("parent_index").array
        F_q.array[:] = F.array[parent]
        volume_q.array[:] = volume.array[parent] / 4
        domains.points.relocate(mesh, tree, global_tree)
        leopart.forms.assemble_vector(b, force)

    in two dimensions, where `F_q` and `volume_q` are properties of the
    points and `force` is a form over them. The mean of the velocity
    gradient over each domain, by which `F` evolves, is then

        grad_u_q.interpolate(grad_u)
        domains.average(grad_u_q, grad_u_p)

    where `grad_u` is an expression compiled for the points.

    The name is that of the material point method's literature, as in
    convected particle domain interpolation (CPDI). That method
    interpolates from the corners of the domains, and this one evaluates
    at points inside them.
    """

    def __init__(self, particles: Particles,
                 points_per_edge: int = 2) -> None:
        """Collective.

        Args:
            particles: The particles.
            points_per_edge: The number n of points along each edge of a
                domain, which has n^2 points in two dimensions and n^3
                in three.
        """
        self._cpp_object = _cpp.ParticleDomains(
            particles._cpp_object, points_per_edge)
        self._points = Particles.__new__(Particles)
        self._points._cpp_object = self._cpp_object.points()

    @property
    def points(self) -> Particles:
        """The points, the same object for the life of the domains. There
        are none until `place`.

        Their int32 properties `"parent_rank"` and `"parent_index"` are
        the process and the index there that the particle of each point
        had at the last `place`. Until the points are relocated, all
        those of a process are of its own particles, so `parent_index`
        indexes the particles' arrays.
        """
        return self._points

    def place(self, current_edges: npt.NDArray[np.floating]) -> None:
        """Replace the points by new ones over the particles' domains.

        With n points along an edge, they are at the centres of n equal
        parts of each: for n = 2, at x + E (+-1/4, +-1/4) for a particle
        at x whose edges are the columns of E.

        Each point is put in its particle's cell, whether or not that
        contains it, so relocate the points before they are used. Their
        properties are zero, other than those that `points` describes.
        Collective.

        Args:
            current_edges: The edges of each particle's domain as it is
                now, the columns of a matrix: a C-contiguous array of
                shape (number of particles, gdim, gdim) and of the
                positions' dtype.
        """
        self._cpp_object.place(current_edges)

    def average(self, source: Property, target: Property) -> None:
        """Set a property of the particles to the mean of a property of
        the points over each particle's, whichever processes they are on.
        Collective.

        The sum over a particle's points is divided by the number that
        were placed, so a point deleted since, such as by relocating it
        out of the mesh, counts as zero.

        The particles must not have been added, deleted or relocated
        since `place`.

        Args:
            source: The property of the points, of the positions' dtype.
            target: The property of the particles, of the same dtype and
                value size.
        """
        self._cpp_object.average(source._cpp_object, target._cpp_object)
