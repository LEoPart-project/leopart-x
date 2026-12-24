# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Transfers between functions of a mesh and properties of particles:
functions and their gradients evaluated at the particles, and properties
projected onto functions cell by cell."""

from __future__ import annotations

import typing

import leopart.cpp as _cpp

if typing.TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    import dolfinx
    from leopart.particles import Particles, Property


def transfer_to_particles(particles: Particles, prop: Property,
                          f: dolfinx.fem.Function) -> None:
    """Set a property to a function at the particles.

    A basis that is not mapped from the reference cell by the identity,
    such as Raviart-Thomas or Nedelec, is pushed forward. Mixed spaces
    are not supported, but a function in a subspace of one is. The
    values of ghost DoFs are read, so the function must have been
    scattered forward.

    Args:
        particles: The particles.
        prop: The property of `particles`, of the function's dtype. It
            may have more components than the function has, the rest
            of which are set to zero.
        f: The function, on a mesh of the geometry dtype of the
            particles' positions.

    Raises:
        RuntimeError: If the space is mixed, the property's value size is
            less than the function's, or the pull-back of a particle to
            its cell does not converge.
    """
    _cpp.transfer_to_particles(
        particles._cpp_object, prop._cpp_object, f._cpp_object)


def accumulate_to_particles(
        particles: Particles, prop: Property, prop_scale: float,
        f_scale: float, f: dolfinx.fem.Function) -> None:
    """As `transfer_to_particles`, setting the property to
    `prop_scale * prop + f_scale * f` at the particles in one pass.
    With `prop_scale` zero the property is not read.

    Args:
        particles: The particles.
        prop: The property of `particles`.
        prop_scale: The scaling of the property.
        f_scale: The scaling of the function.
        f: The function.
    """
    _cpp.accumulate_to_particles(
        particles._cpp_object, prop._cpp_object, prop_scale, f_scale,
        f._cpp_object)


def transfer_gradient_to_particles(particles: Particles, prop: Property,
                                   f: dolfinx.fem.Function) -> None:
    """Set a property to the gradient of a function at the particles.

    Args:
        particles: The particles.
        prop: The property of `particles`, with the value size of `f`
            times the geometric dimension of the mesh: each component
            of `f` followed by its derivative in each direction, as
            `ufl.grad(f)` has.
        f: The function, as for `transfer_to_particles`, except that a
            space whose basis is not mapped from the reference cell by
            the identity, such as Raviart-Thomas, is supported on
            affine cells only.
    """
    _cpp.transfer_gradient_to_particles(
        particles._cpp_object, prop._cpp_object, f._cpp_object)


def evaluate_at_particles(
        particles: Particles,
        f: dolfinx.fem.Function) -> npt.NDArray[np.floating]:
    """A function at the particles, as `transfer_to_particles` gives
    it.

    Args:
        particles: The particles.
        f: The function.

    Returns:
        A new array of shape (number of particles, value size).
    """
    return _cpp.evaluate_at_particles(particles._cpp_object, f._cpp_object)


def evaluate_gradient_at_particles(
        particles: Particles,
        f: dolfinx.fem.Function) -> npt.NDArray[np.floating]:
    """The gradient of a function at the particles, as
    `transfer_gradient_to_particles` gives it.

    Args:
        particles: The particles.
        f: The function.

    Returns:
        A new array of shape (number of particles, value size *
        geometric dimension).
    """
    return _cpp.evaluate_gradient_at_particles(
        particles._cpp_object, f._cpp_object)


def evaluate_value_and_gradient_at_particles(
        particles: Particles, f: dolfinx.fem.Function,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """A function and its gradient at the particles, with the particles
    pulled back to their cells once for both.

    Args:
        particles: The particles.
        f: The function.

    Returns:
        The arrays of `evaluate_at_particles` and of
        `evaluate_gradient_at_particles`.
    """
    return _cpp.evaluate_value_and_gradient_at_particles(
        particles._cpp_object, f._cpp_object)


def transfer_to_function(
        f: dolfinx.fem.Function, particles: Particles, prop: Property,
        cells: npt.NDArray[np.int32] | None = None) -> None:
    """Set a function to the l_2 projection of a property of particles,
    cell by cell: the function u of the space that minimises

        sum_p (u(x_p) - u_p)^2

    over the particles of each cell, at x_p with data u_p.

    The space is discontinuous, and its basis scalar-valued, possibly
    blocked, and mapped from the reference cell by the identity, as for
    discontinuous Lagrange elements. On a continuous space, assemble
    the projection with `leopart.forms`.

    Args:
        f: The function.
        particles: The particles, in the function's mesh.
        prop: The property of `particles`, of the function's dtype, with
            a component for each block of the space.
        cells: The cells to project in, owned by this process, as an
            int32 array. The DoFs of the other cells are left as they
            are, so cells that hold too few particles can be left out.
            By default, every owned cell.

    Raises:
        RuntimeError: If the space does not qualify, or the particles
            of a cell to project in do not determine its DoFs: too few
            of them, or a degenerate layout. Some cells' DoFs are then
            already overwritten.
    """
    _cpp.transfer_to_function(
        f._cpp_object, particles._cpp_object, prop._cpp_object, cells)


def transfer_to_function_constrained(
        f: dolfinx.fem.Function, particles: Particles, prop: Property,
        lb: float, ub: float) -> None:
    """As `transfer_to_function`, with the function's DoFs bounded from
    below and above. Scalar spaces only.

    Args:
        f: The function.
        particles: The particles, in the function's mesh.
        prop: The scalar property of `particles`.
        lb: The lower bound of the DoFs.
        ub: The upper bound of the DoFs.

    Raises:
        RuntimeError: If the space is blocked, a cell has fewer
            particles than basis functions, or its problem has no
            solution. Some cells' DoFs are then already overwritten.
    """
    _cpp.transfer_to_function_constrained(
        f._cpp_object, particles._cpp_object, prop._cpp_object, lb, ub)
