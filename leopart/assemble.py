# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Sums over particles assembled into DOLFINx matrices and vectors.

The particles' mass matrix on a function space with basis phi_i is

    M_ij = sum_p phi_i(x_p) phi_j(x_p)

and the load vector of a particle field u_p is

    b_i = sum_p phi_i(x_p) u_p,

for particles at x_p. They are the matrix and the right-hand side of the
l_2 projection of the field onto the space, which
`leopart.cpp.transfer_to_function` solves cell by cell on a
discontinuous space. Assembled here, they serve a continuous space too,
and can be added to the matrices and vectors of other forms.

DOLFINx does the assembly, from a form whose kernel holds the particles,
so the matrices and vectors are those that DOLFINx assembles into, with
the same conventions.
"""

from __future__ import annotations

import typing

import numpy as np

import dolfinx
import leopart.cpp

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from petsc4py import PETSc

    import numpy.typing as npt


def _cell_coefficients(
        V: dolfinx.fem.FunctionSpace,
) -> dict[tuple[dolfinx.fem.IntegralType, int], npt.NDArray]:
    return {(dolfinx.fem.IntegralType.cell, 0):
            leopart.cpp.cell_coefficients(V._cpp_object)}


def assemble_matrix(
        A: dolfinx.la.MatrixCSR | PETSc.Mat,
        V: dolfinx.fem.FunctionSpace,
        particles: leopart.cpp.Particles_float32
        | leopart.cpp.Particles_float64,
        bcs: Sequence[dolfinx.fem.DirichletBC] | None = None,
        diag: float = 1.0) -> dolfinx.la.MatrixCSR | PETSc.Mat:
    """Add the particles' mass matrix on a function space to a matrix.

    The space may be continuous. Its basis must be scalar-valued,
    possibly blocked, and mapped from the reference cell by the
    identity, as for Lagrange elements. On a blocked space each block
    has the mass matrix, and blocks are not coupled.

    As `dolfinx.fem.assemble_matrix` and
    `dolfinx.fem.petsc.assemble_matrix` into a given matrix: the matrix
    is neither zeroed nor finalised, so that other forms can be
    assembled into it too. Rows and columns of DoFs with a boundary
    condition are left out, and `diag` is put on their diagonal. In a
    `MatrixCSR` it is added, so pass zero if another form's assembly
    sets it. In a PETSc `Mat` it is set, so the value of the last
    assembly stands, and the matrix is to be flushed
    (`A.assemble(PETSc.Mat.AssemblyType.FLUSH)`) before another form is
    assembled into it.

    The particles are read as they are now. Assemble again once they
    have been relocated, added or deleted.

    Args:
        A: The matrix, with a sparsity pattern that couples the DoFs of
            each cell, as the matrix of a mass form on `V` has.
        V: The function space of the test and trial functions.
        particles: The particles, in a mesh of the geometry dtype of
            `V`'s.
        bcs: Boundary conditions.
        diag: The value put on the diagonal of DoFs with a boundary
            condition.

    Returns:
        `A`.

    Raises:
        RuntimeError: If the space's basis does not qualify, or the
            pull-back of a particle to its cell does not converge.
    """
    a = dolfinx.fem.Form(leopart.cpp.mass_form(V._cpp_object, particles))
    coeffs = _cell_coefficients(V)
    if isinstance(A, dolfinx.la.MatrixCSR):
        return dolfinx.fem.assemble_matrix(A, a, bcs, diag, coeffs=coeffs)
    from dolfinx.fem import petsc
    return petsc.assemble_matrix(A, a, bcs, diag, coeffs=coeffs)


def assemble_vector(
        b: npt.NDArray[np.floating] | PETSc.Vec,
        V: dolfinx.fem.FunctionSpace,
        particles: leopart.cpp.Particles_float32
        | leopart.cpp.Particles_float64,
        field: leopart.cpp.Field_float32
        | leopart.cpp.Field_float64,
) -> npt.NDArray[np.floating] | PETSc.Vec:
    """Add the load vector of a particle field on a function space to a
    vector.

    The space is as for `assemble_matrix`. On a blocked space, block k
    is the load of the field's kth component.

    As `dolfinx.fem.assemble_vector` and
    `dolfinx.fem.petsc.assemble_vector` into a given vector: the vector
    is not zeroed, and the values added to ghost DoFs are left for the
    caller to send to their owners.

    The particles and the field are read as they are now.

    Args:
        b: The vector. An array holds the owned and ghost DoFs, as the
            `array` of a `dolfinx.la.Vector` does.
        V: The function space of the test function.
        particles: The particles, in a mesh of the geometry dtype of
            `V`'s.
        field: The field of `particles`, of the dtype of `b`, with one
            component for each block of `V`.

    Returns:
        `b`.

    Raises:
        RuntimeError: If the space's basis does not qualify, the
            field's value size is not the space's block size, or the
            pull-back of a particle to its cell does not converge.
    """
    L = dolfinx.fem.Form(
        leopart.cpp.load_form(V._cpp_object, particles, field))
    coeffs = _cell_coefficients(V)
    if isinstance(b, np.ndarray):
        dolfinx.fem.assemble_vector(b, L, coeffs=coeffs)
        return b
    from dolfinx.fem import petsc
    return petsc.assemble_vector(b, L, coeffs=coeffs)


def apply_lifting(
        b: npt.NDArray[np.floating] | PETSc.Vec,
        V: dolfinx.fem.FunctionSpace,
        particles: leopart.cpp.Particles_float32
        | leopart.cpp.Particles_float64,
        bcs: Sequence[dolfinx.fem.DirichletBC],
        x0: npt.NDArray[np.floating] | PETSc.Vec | None = None,
        alpha: float = 1.0) -> npt.NDArray[np.floating] | PETSc.Vec:
    """Subtract from a vector what the columns of the particles' mass
    matrix that `assemble_matrix` leaves out would have contributed,
    for the values of their boundary conditions.

    As `dolfinx.fem.apply_lifting` and `dolfinx.fem.petsc.apply_lifting`
    for one form: with M the mass matrix without boundary conditions and
    g the values of the boundary conditions,

        b <- b - alpha M (g - x0)

    over the columns of DoFs with a boundary condition. The values
    added to ghost DoFs are left for the caller to send to their owners,
    and the boundary values are not set in `b`.

    The particles are read as they are now.

    Args:
        b: The vector. An array holds the owned and ghost DoFs, as the
            `array` of a `dolfinx.la.Vector` does.
        V: The function space of the test and trial functions.
        particles: The particles, in a mesh of the geometry dtype of
            `V`'s.
        bcs: Boundary conditions on `V`.
        x0: A vector of `V`, of the kind of `b`, with its ghost values
            up to date. Zero if `None`.
        alpha: The scaling of the lifting.

    Returns:
        `b`.

    Raises:
        RuntimeError: As `assemble_matrix`.
    """
    a = dolfinx.fem.Form(leopart.cpp.mass_form(V._cpp_object, particles))
    coeffs = [_cell_coefficients(V)]
    x0 = [] if x0 is None else [x0]
    if isinstance(b, np.ndarray):
        dolfinx.fem.apply_lifting(b, [a], [bcs], x0, alpha, coeffs=coeffs)
        return b
    from dolfinx.fem import petsc
    return petsc.apply_lifting(b, [a], [bcs], x0, alpha, coeffs=coeffs)
