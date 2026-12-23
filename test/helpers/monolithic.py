# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""The PDE-constrained projection solved as one block system: slow, and
the reference that the statically condensed projection is tested
against. It needs PETSc with MUMPS."""

from petsc4py import PETSc

import dolfinx.fem.petsc
import leopart
import ufl


def solve(forms, entity_map, particles, prop):
    """Assemble and solve the block system of the PDE-constrained
    projection of a particle property.

    Args:
        forms: The UFL forms (`leopart.projection.PDEProjectionForms`).
        entity_map: The entity map of the mesh of the facets.
        particles: The particles.
        prop: The property of `particles` to project.

    Returns:
        The projection, the Lagrange multiplier and the flux variable,
        with their ghosts up to date.
    """
    a = dolfinx.fem.form(
        [[forms.N, forms.G, forms.L],
         [ufl.adjoint(forms.G), None, forms.H],
         [ufl.adjoint(forms.L), ufl.adjoint(forms.H), forms.B]],
        entity_maps=[entity_map])
    rhs = dolfinx.fem.form([forms.Q, forms.R, forms.S],
                           entity_maps=[entity_map])
    spaces = [dolfinx.fem.FunctionSpace(V.mesh, V.ufl_element(), V_cpp)
              for V, V_cpp in zip(
                  (forms.N.arguments()[0].ufl_function_space(),
                   forms.R.arguments()[0].ufl_function_space(),
                   forms.B.arguments()[0].ufl_function_space()),
                  (a[0][0].function_spaces[0], a[1][0].function_spaces[0],
                   a[2][2].function_spaces[0]))]
    W = spaces[0]

    # The particles' mass matrix goes into the block of N, and their
    # load vector into the first block of the right-hand side
    A = dolfinx.fem.petsc.create_matrix(a, kind="nest")
    A.zeroEntries()
    dolfinx.fem.petsc.assemble_matrix(A, a, bcs=[])
    leopart.forms.assemble_matrix(
        A.getNestSubMatrix(0, 0), leopart.forms.mass_form(W, particles))
    A.assemble()

    b = dolfinx.fem.petsc.create_vector(spaces, kind="nest")
    b_blocks = b.getNestSubVecs()
    for b_block, form in zip(b_blocks, rhs):
        with b_block.localForm() as b_local:
            b_local.set(0)
        if form is not None:
            dolfinx.fem.petsc.assemble_vector(b_block, form)
    leopart.forms.assemble_vector(
        b_blocks[0], leopart.forms.load_form(W, particles, prop))
    for b_block in b_blocks:
        b_block.ghostUpdate(addv=PETSc.InsertMode.ADD,
                            mode=PETSc.ScatterMode.REVERSE)

    # Each process's rows of the converted matrix are its rows of the
    # three blocks in turn
    A_aij = A.convert("aij")
    b_aij, x_aij = A_aij.createVecLeft(), A_aij.createVecRight()
    offset = 0
    for b_block in b_blocks:
        n = b_block.getLocalSize()
        b_aij.array_w[offset:offset + n] = b_block.array_r
        offset += n
    ksp = PETSc.KSP().create(W.mesh.comm)
    ksp.setOperators(A_aij)

    # The system is symmetric and indefinite, with a zero block on its
    # diagonal, and badly scaled when beta is small. MUMPS pivots, and
    # needs more than its estimate of the work memory to do so.
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")
    ksp.setOptionsPrefix("monolithic_")
    PETSc.Options()["monolithic_mat_mumps_icntl_14"] = 500
    ksp.setFromOptions()
    ksp.solve(b_aij, x_aij)
    assert ksp.getConvergedReason() > 0

    solution = [dolfinx.fem.Function(V) for V in spaces]
    offset = 0
    for f in solution:
        n = f.function_space.dofmap.index_map.size_local
        f.x.array[:n] = x_aij.array_r[offset:offset + n]
        f.x.scatter_forward()
        offset += n
    for obj in (ksp, x_aij, b_aij, A_aij, b, A):
        obj.destroy()
    return solution
